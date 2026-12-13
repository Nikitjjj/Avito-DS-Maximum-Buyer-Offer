"""Qwen2.5-3B buyer-span QLoRA with answer-only vocabulary projection."""
from __future__ import annotations
import argparse, importlib.util, json, math, os, re, subprocess, sys, time
from pathlib import Path
os.environ.setdefault('DISABLE_SAFETENSORS_CONVERSION','1')
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import pandas as pd
import torch
from src.neural_utils import answer_labels, answer_only_loss, first_token_none_probability
from src.data import NONE, Chat, Message, load_split
from src.long_dialogue import collapse_media
from src.contracts import write_stage_rows, read_stage_rows
from src.postprocess import clean_span as contract_clean, Guard
from src.metrics import scores
from src.jobs.train_buyer_qa import average_pools
MODEL='Qwen/Qwen2.5-3B-Instruct'; OUT=ROOT/'artifacts/alternative_models/qwen25_3b_lora'; MAX_LEN=1536
INSTRUCTION='Извлеки максимальную цену, которую покупатель предложил или явно готов заплатить. Ответь только точной подстрокой из сообщений покупателя или NONE, если цены нет.'
def clean_span(s): return re.sub(r'[?\s]+$', '', s).lstrip()

def prompt_ids(chat, tokenizer, reserve):
    # Keep the chat template and most recent complete turns. If one remaining
    # turn alone is too long, trim its oldest tokens and retain its role label.
    turns=list(collapse_media(chat.messages))
    def render(items):
        return '\n'.join(('Продавец: ' if m.seller else 'Покупатель: ')+m.text for m in items)
    def encode(body):
        return tokenizer.apply_chat_template([{'role':'system','content':INSTRUCTION},{'role':'user','content':f'Категория: {chat.vertical}\n{body}'}],tokenize=True,add_generation_prompt=True,return_dict=False)
    limit=MAX_LEN-reserve
    while len(turns)>1:
        ids=encode(render(turns))
        if len(ids)<=limit:return ids
        turns.pop(0)
    body=render(turns); ids=encode(body)
    if len(ids)<=limit:return ids
    role=('Продавец: ' if turns[0].seller else 'Покупатель: ') if turns else ''
    text_ids=tokenizer.encode(turns[0].text if turns else '',add_special_tokens=False)
    lo,hi=0,len(text_ids)
    while lo<hi:
        mid=(lo+hi)//2
        candidate=encode(role+tokenizer.decode(text_ids[mid:],skip_special_tokens=False,clean_up_tokenization_spaces=False))
        if len(candidate)>limit:lo=mid+1
        else:hi=mid
    ids=encode(role+tokenizer.decode(text_ids[lo:],skip_special_tokens=False,clean_up_tokenization_spaces=False))
    if len(ids)>limit:raise ValueError('prompt template exceeds token budget')
    return ids

def training_row(chat,tokenizer):
    answer=tokenizer.encode(clean_span(chat.target) if chat.target!=NONE else NONE,add_special_tokens=False)
    if not answer or len(answer)+1>=MAX_LEN: raise ValueError('answer exceeds context')
    prompt=prompt_ids(chat,tokenizer,len(answer)+1)
    return answer_labels(prompt,answer,tokenizer.eos_token_id)

def collate(rows,pad_id):
    width=max(len(ids) for ids,_ in rows)
    ids=torch.tensor([x+[pad_id]*(width-len(x)) for x,_ in rows],device='cuda')
    labels=torch.tensor([y+[-100]*(width-len(y)) for _,y in rows],device='cuda')
    mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x,_ in rows],device='cuda')
    return ids,labels,mask

def grounded_pool(answer,p_none,chat):
    answer=clean_span(answer)
    if answer==NONE:return {NONE:1.},False
    if not answer or contract_clean(answer,Guard())!=answer or not any(answer in text for text in chat.buyers):return {NONE:1.},True
    return {NONE:float(p_none),answer:float(1-p_none)},False

def first_none_ids(tokenizer):
    ids=[]
    for text in ('NONE',' NONE'):
        tokens=tokenizer.encode(text,add_special_tokens=False)
        if tokens:ids.append(tokens[0])
    if not ids:raise ValueError('NONE tokenization is empty')
    return sorted(set(ids))

def infer(model,tokenizer,chats):
    pools=[]; invalid=0; probabilities=[]; model.eval(); ids_none=first_none_ids(tokenizer)
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for chat in chats:
            prompt=prompt_ids(chat,tokenizer,24)
            ids=torch.tensor([prompt],device='cuda');mask=torch.ones_like(ids)
            output=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=24,do_sample=False,output_scores=True,return_dict_in_generate=True,pad_token_id=tokenizer.pad_token_id,use_cache=True)
            prob=first_token_none_probability(output.scores[0],ids_none).item(); probabilities.append(prob)
            text=tokenizer.decode(output.sequences[0,len(prompt):],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            pool,bad=grounded_pool(text,prob,chat);pools.append(pool);invalid+=bad
    return pools,invalid,probabilities

def prepare_frozen_4bit_model(model):
    """Freeze the quantized base and checkpoint activations without upcasting embeddings."""
    if not getattr(model, 'is_loaded_in_4bit', False):
        raise ValueError('Expected a 4-bit base model')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model

def load_model(lora_dropout=0.):
    missing=[x for x in ('bitsandbytes','peft','accelerate') if importlib.util.find_spec(x) is None]
    if missing:raise RuntimeError('Missing packages: '+', '.join(missing))
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model
    tokenizer=AutoTokenizer.from_pretrained(MODEL,use_fast=True);tokenizer.pad_token=tokenizer.eos_token
    config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True)
    base=AutoModelForCausalLM.from_pretrained(MODEL,quantization_config=config,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
    base.config.use_cache=False
    base=prepare_frozen_4bit_model(base)
    base.get_input_embeddings().to(torch.bfloat16)
    base.get_output_embeddings().to(torch.bfloat16)
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=lora_dropout,bias='none',target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],task_type='CAUSAL_LM'))
    return model,tokenizer

def worker(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    missing=[x for x in ('bitsandbytes','peft','accelerate') if importlib.util.find_spec(x) is None]
    if missing:raise RuntimeError('Missing packages: '+', '.join(missing))
    import bitsandbytes as bnb
    torch.manual_seed(42+a.fold);torch.cuda.reset_peak_memory_stats();started=time.monotonic();check=a.vram_check or a.smoke_test
    dest=(ROOT/'artifacts/holdout_comparison/qwen25_3b_lora' if a.holdout else OUT/('checks' if check else f'fold_{a.fold}'));dest.mkdir(parents=True,exist_ok=True)
    if a.holdout:
        from src.holdout_experiment import load_holdout
        train, held = load_holdout(ROOT/'data')
        test = [] if a.skip_test else load_split(ROOT/'data','test')
    else:
        chats=load_split(ROOT/'data','train')+load_split(ROOT/'data','val');test=load_split(ROOT/'data','test');folds=pd.read_parquet(ROOT/'artifacts/folds.parquet')
        if list(folds.key)!=[c.key for c in chats] or list(folds.chat_id)!=[c.chat_id for c in chats] or set(folds.fold)!=set(range(5)):raise ValueError('fold mismatch')
        train=[c for c,f in zip(chats,folds.fold) if f!=a.fold];held=[c for c,f in zip(chats,folds.fold) if f==a.fold]
    train_total=len(train)
    if check:
        train=(sorted(train,key=lambda c:sum(len(m.text) for m in c.messages),reverse=True)[:max(8,a.micro_batch)] if a.vram_check else train[:8]);held=held[:2];test=[]
    model,tok=load_model()
    if a.vram_check:
        # A single long buyer turn forces the actual 1536-token training path.
        stress=Chat('stress:0','stress','Goods',(Message(('цена ' * 4000)+' 1500',False),),'1500')
        train=[stress]*a.micro_batch+train
    rows=[training_row(c,tok) for c in train]
    if a.vram_check and max(map(lambda row:len(row[0]),rows))!=MAX_LEN:raise RuntimeError('VRAM check did not reach 1536 tokens')
    order=sorted(range(len(rows)),key=lambda i:len(rows[i][0]),reverse=a.vram_check)
    groups=[order[i:i+a.micro_batch] for i in range(0,len(order),a.micro_batch)]
    if not check:np.random.default_rng(42+a.fold).shuffle(groups)
    opt=bnb.optim.AdamW8bit((p for p in model.parameters() if p.requires_grad),lr=2e-4);opt.zero_grad(set_to_none=True);model.train();step=0;step_start=time.monotonic();first_loss=None
    for batch_no,group in enumerate(groups):
        ids,labels,mask=collate([rows[i] for i in group],tok.pad_token_id)
        # Call the decoder backbone directly; its LM head never sees prompt positions.
        with torch.autocast('cuda',dtype=torch.bfloat16):
            hidden=model.get_base_model().model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
            loss=answer_only_loss(hidden,labels,model.get_base_model().lm_head)
        if not torch.isfinite(loss):raise RuntimeError('non-finite loss')
        first_loss=float(loss.detach());(loss/a.grad_accum).backward()
        if not any(p.grad is not None for n,p in model.named_parameters() if 'lora_' in n):raise RuntimeError('no LoRA gradients')
        if (batch_no+1)%a.grad_accum==0 or batch_no+1==len(groups) or check:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);opt.step();opt.zero_grad(set_to_none=True);step+=1
            if step % 100 == 0:
                print(json.dumps({'updates': step, 'batches_done': batch_no+1, 'batches_total': len(groups), 'seconds': time.monotonic()-started}), flush=True)
            if check:break
    if a.holdout and not check:
        model.save_pretrained(dest/'adapter');tok.save_pretrained(dest/'adapter')
    torch.cuda.synchronize();elapsed_step=time.monotonic()-step_start
    pools,invalid,none_probs=infer(model,tok,held+test)
    peak=torch.cuda.max_memory_reserved()/2**20
    info={'fold':a.fold,'peak_vram_mib':peak,'seconds':time.monotonic()-started,'step_seconds':elapsed_step,'loss':first_loss,'max_train_tokens':max(len(rows[i][0]) for i in groups[0]),'micro_batch':a.micro_batch,'grad_accum':a.grad_accum,'train_dialogues_full':train_total,'approx_train_seconds':elapsed_step*math.ceil(train_total/a.micro_batch) if check else elapsed_step,'non_verbatim':invalid,'inference_count':len(held+test),'non_verbatim_rate':invalid/len(held+test) if held+test else 0.,'first_none_token_ids':first_none_ids(tok),'sample_first_token_p_none':none_probs[:5],'status':'ok' if peak<7680 else 'vram_limit_exceeded'}
    if held and not check:
        predictions=[max(p,key=p.get) for p in pools[:len(held)]]
        targets=[c.target for c in held]; verticals=[c.vertical for c in held]
        info['held_scores']=scores(targets,predictions,verticals)
        if a.fold==0 and not a.holdout:
            from src.jobs.build_string_ensemble import normalize
            with (ROOT/'artifacts/ruroberta_long/oof.jsonl').open(encoding='utf8') as f:
                baseline={r['key']:normalize(r) for r in map(json.loads,f) if r['fold']==0}
            blended=[]; reference=[]
            for c,pool in zip(held,pools):
                base=baseline[c.key]; mix={key:.75*base.get(key,0.)+.25*pool.get(key,0.) for key in set(base)|set(pool)}
                blended.append(max(mix,key=mix.get));reference.append(max(base,key=base.get))
            info['fold0_ruroberta_macro_f1']=scores(targets,reference,verticals)['Macro-F1']
            info['fold0_ruroberta_plus_qwen_macro_f1']=scores(targets,blended,verticals)['Macro-F1']
            info['fold0_ensemble_lift']=info['fold0_ruroberta_plus_qwen_macro_f1']-info['fold0_ruroberta_macro_f1']
    tag='vram' if a.vram_check else 'smoke' if a.smoke_test else 'fit'
    (dest/f'{tag}.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)
    if peak>=7680:raise RuntimeError('peak reserved exceeds 7.5 GiB')
    if check:
        write_stage_rows(dest/f'{tag}_held.jsonl',held,pools,[a.fold]*len(held));read_stage_rows(dest/f'{tag}_held.jsonl',held,[a.fold]*len(held));return
    model.save_pretrained(dest/'adapter');tok.save_pretrained(dest/'adapter')
    write_stage_rows(dest/'held.jsonl',held,pools[:len(held)],[a.fold]*len(held));write_stage_rows(dest/'test.jsonl',test,pools[len(held):],[-1]*len(test))
    read_stage_rows(dest/'held.jsonl',held,[a.fold]*len(held));read_stage_rows(dest/'test.jsonl',test,[-1]*len(test))

def aggregate():
    chats=load_split(ROOT/'data','train')+load_split(ROOT/'data','val');test=load_split(ROOT/'data','test');folds=pd.read_parquet(ROOT/'artifacts/folds.parquet').fold.to_numpy()
    if not all((OUT/f'fold_{i}'/'held.jsonl').exists() and (OUT/f'fold_{i}'/'test.jsonl').exists() for i in range(5)):return
    oof=[None]*len(chats);tests=[]
    for i in range(5):
        ix=np.flatnonzero(folds==i); held=[chats[j] for j in ix];p=read_stage_rows(OUT/f'fold_{i}'/'held.jsonl',held,[i]*len(held))
        for j,pool in zip(ix,p):oof[j]=pool
        tests.append(read_stage_rows(OUT/f'fold_{i}'/'test.jsonl',test,[-1]*len(test)))
    write_stage_rows(OUT/'oof.jsonl',chats,oof,folds.tolist());write_stage_rows(OUT/'test.jsonl',test,[average_pools([x[i] for x in tests]) for i in range(len(test))],[-1]*len(test))
    read_stage_rows(OUT/'oof.jsonl',chats,folds.tolist());read_stage_rows(OUT/'test.jsonl',test,[-1]*len(test))

def main():
    p=argparse.ArgumentParser();p.add_argument('--folds',default='0');p.add_argument('--resume',action='store_true');p.add_argument('--vram-check',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--micro-batch',type=int,default=1);p.add_argument('--grad-accum',type=int,default=16);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--fold',type=int,default=0,help=argparse.SUPPRESS);p.add_argument('--holdout',action='store_true');p.add_argument('--skip-test',action='store_true');a=p.parse_args()
    if a.vram_check and a.smoke_test:p.error('choose one check')
    if a.micro_batch<1 or a.grad_accum<1:p.error('invalid batch size')
    if a.holdout and (not a.worker or a.smoke_test or a.vram_check):p.error('holdout requires --worker and a full run')
    if a.worker:worker(a);return
    folds=[int(x) for x in a.folds.split(',')]
    if not folds or len(folds)!=len(set(folds)) or any(f not in range(5) for f in folds):p.error('folds must be unique integers 0..4')
    for fold in folds:
        directory=OUT/f'fold_{fold}'
        if a.resume and not(a.vram_check or a.smoke_test) and all((directory/x).exists() for x in ['fit.json','held.jsonl','test.jsonl','adapter/adapter_config.json']):print(f'Skip completed fold {fold}',flush=True);continue
        cmd=[sys.executable,__file__,'--worker','--fold',str(fold),'--micro-batch',str(a.micro_batch),'--grad-accum',str(a.grad_accum)]
        if a.vram_check:cmd.append('--vram-check')
        if a.smoke_test:cmd.append('--smoke-test')
        run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);print(run.stdout,flush=True)
        if run.returncode and 'out of memory' in run.stdout.lower() and a.micro_batch>1:
            cmd[cmd.index('--micro-batch')+1]=str(max(1,a.micro_batch//2));cmd[cmd.index('--grad-accum')+1]=str(a.grad_accum*2);run=subprocess.run(cmd)
        if run.returncode:raise SystemExit(run.returncode)
    if not(a.vram_check or a.smoke_test):aggregate()
if __name__=='__main__':main()
