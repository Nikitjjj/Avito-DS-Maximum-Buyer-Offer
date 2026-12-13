"""QLoRA training, generation and optional candidate scoring, each resumable."""
import argparse
import contextlib
import json
import math
import re
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from src.amounts import offers
from src.contracts import atomic_json, read_stage_rows
from src.data import NONE, Chat, Message, load_split
from src.holdout_experiment import load_holdout
from src.jobs import train_qwen3b_lora as base
from src.jobs.llm_ensemble.common import OUT, bind, signature, save_checkpoint, read_rows, write_rows, rng_state, restore_rng
from src.jobs.llm_ensemble.prompt import prompt_ids, training_row
MODELS={'qwen':'Qwen/Qwen2.5-7B-Instruct','tlite':'t-tech/T-lite-it-1.0'}

def candidates(chat, pool):
    spans = {s.text for text in chat.buyers for s in offers(text, expanded=True)}
    spans.update(s for s in sorted(pool, key=pool.get, reverse=True)[:10] if s != NONE)
    for span in list(spans):
        trimmed = re.sub(r'[)\]]+$', '', span).strip()
        trimmed = re.sub(r'(?<=\d)\.$', '', trimmed)
        spans.add(trimmed)
        upper = re.match(r'^\d+(?:[.,]\d+)?\s*[-–]\s*(\d.*)$', trimmed)
        if upper:
            spans.add(upper.group(1))
    return [NONE] + sorted(s for s in spans if s and s != NONE and any(s in t for t in chat.buyers))


@torch.inference_mode()
def score_candidates(model, tok, chat, spans):
    answers = [tok.encode(s, add_special_tokens=False) + [tok.eos_token_id] for s in spans]
    prompt = prompt_ids(chat, tok, max(map(len, answers)), base.MAX_LEN)
    backbone = model.get_base_model().model
    head = model.get_base_model().lm_head
    device = next(model.parameters()).device
    precision = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()
    with precision:
        first = backbone(input_ids=torch.tensor([prompt], device=device), use_cache=True)
        cache = first.past_key_values
        first_lp = head(first.last_hidden_state[:, -1]).float().log_softmax(-1)[0]
        values = {}
        for span, answer in zip(spans, answers):
            cache.crop(len(prompt))
            rest = backbone(input_ids=torch.tensor([answer[:-1]], device=device),
                            past_key_values=cache, use_cache=True)
            lp = head(rest.last_hidden_state[0]).float().log_softmax(-1)
            labels = torch.tensor(answer[1:], device=device)
            total = first_lp[answer[0]] + lp.gather(1, labels[:, None]).sum()
            values[span] = {'sum': float(total), 'mean': float(total)/len(answer)}
    return values

def train(model,tok,chats,dest,smoke=False, *, encode_row=training_row):
    import bitsandbytes as bnb
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import get_cosine_schedule_with_warmup
    rows=[encode_row(c,tok,base.MAX_LEN) for c in chats]
    ordered=sorted(range(len(rows)),key=lambda i:len(rows[i][0]))
    blocks=[ordered[i:i+16] for i in range(0,len(rows),16)]
    np.random.default_rng(42).shuffle(blocks)
    order=[i for block in blocks for i in block]
    opt=bnb.optim.AdamW8bit((p for p in model.parameters() if p.requires_grad),lr=2e-4,weight_decay=0.)
    accumulation=16
    updates=math.ceil(len(rows)/accumulation)
    scheduler=get_cosine_schedule_with_warmup(opt,max(1,int(.03*updates)),updates)
    start=0;checkpoint=dest/'progress.pt'
    if checkpoint.exists() and not smoke:
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        set_peft_model_state_dict(model,state['adapter'])
        opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng']);start=state['next_row']
        del state
        print(f'Resuming training at {start}/{len(rows)}',flush=True)
    model.train();opt.zero_grad(set_to_none=True);started=time.monotonic()
    for block_start in range(start,len(order),accumulation):
        block=order[block_start:block_start+accumulation]
        cursor=0
        while cursor<len(block):
            count=min(4,len(block)-cursor)
            while count>1 and max(len(rows[j][0]) for j in block[cursor:cursor+count])*count>1024:
                count-=1
            selected=block[cursor:cursor+count]
            ids,labels,mask=base.collate([rows[j] for j in selected],tok.pad_token_id)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                hidden=model.get_base_model().model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
                loss=base.answer_only_loss(hidden,labels,model.get_base_model().lm_head)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
            (loss*count/len(block)).backward()
            cursor+=count
        grads=[p.grad for n,p in model.named_parameters() if 'lora_' in n and p.grad is not None]
        if not grads or not any(bool(g.count_nonzero()) for g in grads):
            raise RuntimeError('No nonzero LoRA gradients')
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
        opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
        next_row=block_start+len(block)
        if not smoke and (next_row%256==0 or next_row==len(order)):
            save_checkpoint(checkpoint,{'adapter':{k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},
                'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                'rng':rng_state(),'next_row':next_row})
        if next_row%128==0 or next_row==len(order):
            elapsed=time.monotonic()-started
            print(json.dumps({'rows':next_row,'total':len(order),'loss':float(loss.detach()),'seconds':elapsed,
                              'remaining_train_hours':elapsed/(next_row-start)*(len(order)-next_row)/3600}),flush=True)
    if not smoke:
        model.save_pretrained(dest/'adapter');tok.save_pretrained(dest/'adapter')
    return time.monotonic()-started


@torch.inference_mode()
def generate(model,tok,chat):
    prompt=prompt_ids(chat,tok,32,base.MAX_LEN)
    ids=torch.tensor([prompt],device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),max_new_tokens=24,
            do_sample=False,output_scores=True,return_dict_in_generate=True,
            pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,use_cache=True)
    tokens=out.sequences[0,len(prompt):].tolist();answer=[];lp=0.
    for i,token in enumerate(tokens):
        if token==tok.eos_token_id:break
        answer.append(token);lp+=float(out.scores[i][0].float().log_softmax(-1)[token])
    raw=tok.decode(answer,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
    cleaned=base.contract_clean(raw,base.Guard())
    valid=cleaned==NONE or bool(cleaned and any(cleaned in text for text in chat.buyers))
    pn=float(base.first_token_none_probability(out.scores[0],base.first_none_ids(tok)).item())
    return {'span':cleaned if valid else NONE,'raw':raw,'valid':valid,
            'logprob':lp,'prob':math.exp(min(0.,lp)),'p_none_first':pn}


def generate_split(model,tok,chats,path):
    rows=read_rows(path);expected={c.key for c in chats}
    if not rows.keys()<=expected:raise ValueError('Unexpected prediction keys')
    started=time.monotonic();done=0
    with path.open('a',encoding='utf8') as stream:
        for i,c in enumerate(chats):
            if c.key in rows:continue
            row={'key':c.key,'generated':generate(model,tok,c)}
            stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();done+=1
            if done%100==0:
                print(f'Generation {i+1}/{len(chats)}; {done/(time.monotonic()-started):.2f} chats/s',flush=True)


def score_split(model,tok,chats,split,dest):
    filename='held.jsonl' if split=='val' else 'test.jsonl'
    bge=read_stage_rows(OUT/'bge'/filename,chats,[0 if split=='val' else -1]*len(chats)) if (OUT/'bge/fit.json').exists() and (OUT/'bge'/filename).exists() else [{NONE:1.} for _ in chats]
    generations=[read_rows(OUT/name/f'{split}_generated.jsonl') for name in ('qwen','tlite')]
    path=dest/f'{split}_scores.jsonl';rows=read_rows(path);started=time.monotonic();computed=0
    for i,(chat,pool) in enumerate(zip(chats,bge)):
        spans=set(candidates(chat,pool))
        for source in generations:
            if chat.key in source:spans.add(source[chat.key]['generated']['span'])
        previous=rows.get(chat.key,{'key':chat.key,'scores':{}})
        missing=sorted(spans-set(previous['scores']))
        if missing:
            previous['scores'].update(score_candidates(model,tok,chat,missing))
            rows[chat.key]=previous;computed+=1
        if (i+1)%50==0 or i+1==len(chats):
            write_rows(path,rows)
            print(f'Scoring {i+1}/{len(chats)}, updated {computed}, seconds={time.monotonic()-started:.1f}',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--benchmark',type=int,default=0)
    p.add_argument('--mode',choices=['train-generate','score'],default='train-generate')
    p.add_argument('--max-length',type=int,default=1024);a=p.parse_args()
    base.MODEL,base.MAX_LEN=MODELS[a.model],a.max_length
    dest=OUT/a.model;dest.mkdir(parents=True,exist_ok=True)
    config=signature({'model':base.MODEL,'max_length':a.max_length,'version':2})
    if not(a.smoke or a.benchmark):bind(dest,config)
    torch.manual_seed(42);torch.cuda.reset_peak_memory_stats()
    model,tok=base.load_model(lora_dropout=.05)
    chats,val=load_holdout(ROOT/'data')
    if a.smoke or a.benchmark:
        if a.benchmark:
            indices=np.random.default_rng(42).choice(len(chats),min(len(chats),a.benchmark),replace=False)
            sample=[chats[i] for i in indices]
        else:
            stress=Chat('stress','stress','Goods',(Message('цена '*4000+' 1500',False),),'1500')
            sample=[stress,stress]+chats[:4]
        lengths=[len(training_row(c,tok,a.max_length)[0]) for c in sample]
        seconds=train(model,tok,sample,dest,True)
        model.eval();model.gradient_checkpointing_disable()
        generated=generate(model,tok,val[0])
        probe=Chat('probe','probe','Goods',(Message('цена '*4000+' 100 200',False),),None)
        result=score_candidates(model,tok,probe,[NONE,'100','200'])
        atomic_json(dest/('benchmark.json' if a.benchmark else 'smoke.json'),
            {'config':config,'seconds':seconds,'examples':len(sample),'train_lengths':lengths,
             'peak_mib':torch.cuda.max_memory_reserved()/2**20,'generated':generated,'scores':result,
             'rough_train_hours':seconds/len(sample)*len(chats)/3600})
        return
    trained=dest/'trained.json'
    if trained.exists():
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model,load_file(str(dest/'adapter/adapter_model.safetensors')))
    elif a.mode=='train-generate':
        train(model,tok,chats,dest);atomic_json(trained,dict(config, train_on_val=False))
    else:raise ValueError('Scoring requires a trained adapter')
    model.eval();model.gradient_checkpointing_disable()
    for split in ('val','test'):
        chats=load_split(ROOT/'data',split)
        if a.mode=='score':score_split(model,tok,chats,split,dest)
        else:generate_split(model,tok,chats,dest/f'{split}_generated.jsonl')


if __name__=='__main__':main()
