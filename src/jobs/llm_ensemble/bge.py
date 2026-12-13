"""Single-context bge QA with separate boundary losses and resumable training."""
import argparse
import os
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
import json
import math
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, get_linear_schedule_with_warmup
from src.data import NONE, load_split, render, Chat, Message
from src.models.encoder_qa import Feature, Batches, collate, content_offset, joint_logits
from src.neural_utils import freeze_word_embeddings, mask_buyer_logits
from src.holdout_experiment import load_holdout, evaluate
from src.contracts import atomic_json, write_stage_rows
from src.postprocess import Guard, clean_span, thresholds, choose
from src.jobs.llm_ensemble.common import OUT, bind, signature, save_checkpoint, rng_state, restore_rng, write_rows


def prepare(chats,tok,training,limit=768):
    result=[];skipped=0
    for chat in chats:
        text,turns=render(chat,encoder=False)
        enc=tok(text,truncation=True,max_length=limit,return_offsets_mapping=True)
        offsets=[content_offset(text,a,b) for a,b in enc.offset_mapping]
        owners=[next((i for i,(s,e) in enumerate(turns) if s<=a<b<=e),-1) for a,b in offsets]
        gold=[]
        if training and chat.target!=NONE:
            for owner,(lower,upper) in enumerate(turns):
                at=text.find(chat.target,lower,upper)
                while at>=0:
                    starts=[i for i,(a,b) in enumerate(offsets) if a==at and b>a and owners[i]==owner]
                    ends=[i for i,(a,b) in enumerate(offsets) if b==at+len(chat.target) and b>a and owners[i]==owner]
                    gold.extend((a,b) for a in starts for b in ends if 0<=b-a<16)
                    at=text.find(chat.target,at+1,upper)
            if not gold:skipped+=1;continue
        result.append(Feature(enc.input_ids,owners,offsets,text,gold or [(0,0)],chat.vertical))
    print(f'Prepared {len(result)} rows; unaligned/truncated positives skipped={skipped}',flush=True)
    return result


def boundary_loss(logits,targets):
    lp=logits.float().log_softmax(-1)
    return torch.stack([-torch.logsumexp(lp[i,sorted(set(t))],0) for i,t in enumerate(targets)]).mean()


@torch.inference_mode()
def predict(model,tok,chats,features,batch):
    pools=[None]*len(chats);raw={};model.eval()
    for indices,group in Batches(features,batch,42,shuffle=False):
        ids,mask,owners=collate(group,tok.pad_token_id)
        with torch.autocast('cuda',dtype=torch.bfloat16):out=model(input_ids=ids,attention_mask=mask)
        s,e=mask_buyer_logits(out.start_logits.float(),out.end_logits.float(),owners,mask)
        for j,i in enumerate(indices):
            f=group[j];n=len(f.ids)
            joint=joint_logits(s[j:j+1,:n],e[j:j+1,:n],owners[j:j+1,:n],16).flatten()
            null=float(joint[0]);scores={}
            values,indices_top=joint.topk(min(40,joint.numel()))
            for value,index in zip(values.tolist(),indices_top.tolist()):
                a,delta=divmod(index,16);b=a+delta
                if a==0 or b>=n or not math.isfinite(value):continue
                span=clean_span(f.text[f.offsets[a][0]:f.offsets[b][1]],Guard())
                if span and span!=NONE and any(span in t for t in chats[i].buyers):scores[span]=max(scores.get(span,-1e30),value)
            best=max(scores,key=scores.get) if scores else NONE
            margin=scores[best]-null if scores else -100.
            mass=float(torch.sigmoid(torch.tensor(margin)))
            # Preserve the best-vs-null confidence, distribute remaining candidate mass.
            if scores:
                names=list(scores);probs=torch.tensor([scores[x] for x in names]).softmax(0).tolist()
                pools[i]={NONE:1-mass,**{x:mass*p for x,p in zip(names,probs)}}
            else:pools[i]={NONE:1.}
            raw[chats[i].key]={'key':chats[i].key,'span':best,'margin':margin,'prob':mass}
    return pools,raw


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--micro-batch',type=int,default=2);a=p.parse_args()
    dest=OUT/'bge';dest.mkdir(parents=True,exist_ok=True)
    config=signature({'model':'BAAI/bge-m3','epochs':2,'max_length':768,'batch':a.micro_batch})
    if not a.smoke:bind(dest,config)
    torch.manual_seed(42);torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    tok=AutoTokenizer.from_pretrained('BAAI/bge-m3',use_fast=True)
    model=AutoModelForQuestionAnswering.from_pretrained('BAAI/bge-m3',dtype=torch.float32,use_safetensors=False).cuda()
    freeze_word_embeddings(model);model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    train,val=load_holdout(ROOT/'data')
    if a.smoke:
        train=[Chat('stress','stress','Goods',(Message('100 '+'слово '*2000,False),),'100')]*4
    features=prepare(train,tok,True)
    import bitsandbytes as bnb
    opt=bnb.optim.AdamW8bit([
        {'params':[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith('qa_outputs')],'lr':2e-5},
        {'params':model.qa_outputs.parameters(),'lr':4e-4}],weight_decay=.01)
    accum=max(1,16//a.micro_batch);epochs=1 if a.smoke else 2
    updates=math.ceil(math.ceil(len(features)/a.micro_batch)/accum)*epochs
    scheduler=get_linear_schedule_with_warmup(opt,int(.06*updates),updates)
    start_epoch,start_batch=0,0;checkpoint=dest/'progress.pt'
    if checkpoint.exists() and not a.smoke:
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        start_epoch,start_batch=state['epoch'],state['batch'];restore_rng(state['rng']);del state
    for epoch in range(start_epoch,epochs):
        model.train();opt.zero_grad(set_to_none=True)
        loader=Batches(features,a.micro_batch,42+epoch,shuffle=True)
        for k,(_,group) in enumerate(loader):
            if epoch==start_epoch and k<start_batch:continue
            ids,mask,owners=collate(group,tok.pad_token_id)
            with torch.autocast('cuda',dtype=torch.bfloat16):out=model(input_ids=ids,attention_mask=mask)
            s,e=mask_buyer_logits(out.start_logits,out.end_logits,owners,mask)
            loss=(boundary_loss(s,[[x for x,y in f.gold] for f in group])+boundary_loss(e,[[y for x,y in f.gold] for f in group]))/2
            if not torch.isfinite(loss):raise RuntimeError('Non-finite QA loss')
            group_size=min(accum,len(loader)-(k//accum)*accum)
            (loss/group_size).backward()
            if (k+1)%accum==0 or k+1==len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
                if not a.smoke and ((k+1)%512==0 or k+1==len(loader)):
                    end=k+1==len(loader)
                    save_checkpoint(checkpoint,{'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                        'epoch':epoch+1 if end else epoch,'batch':0 if end else k+1,'rng':rng_state()})
            if (k+1)%100==0:print(f'Epoch {epoch+1}: batch {k+1}/{len(loader)}',flush=True)
        if not a.smoke:
            save_checkpoint(dest/'model.pt',model.state_dict());tok.save_pretrained(dest/'tokenizer')
    if a.smoke:
        probe=val[:2];pools,raw=predict(model,tok,probe,prepare(probe,tok,False),a.micro_batch)
        atomic_json(dest/'smoke.json',{'config':config,'peak_mib':torch.cuda.max_memory_reserved()/2**20,'seconds':time.monotonic()-started})
        return
    save_checkpoint(dest/'model.pt',model.state_dict())
    tok.save_pretrained(dest/'tokenizer')
    for split in ('val','test'):
        chats=load_split(ROOT/'data',split)
        pools,raw=predict(model,tok,chats,prepare(chats,tok,False),a.micro_batch)
        write_stage_rows(dest/('held.jsonl' if split=='val' else 'test.jsonl'),chats,pools,[0 if split=='val' else -1]*len(chats))
        write_rows(dest/f'{split}_raw.jsonl',raw)
        if split=='val':
            atomic_json(dest/'metrics.json',evaluate(chats,{'bge':pools}))
            cutoffs=thresholds(chats,pools);atomic_json(dest/'thresholds.json',cutoffs)
        else:
            import csv
            with (dest/'answer.csv').open('w',newline='',encoding='utf8') as stream:
                writer=csv.writer(stream);writer.writerow(['chat_id','target_price'])
                writer.writerows((c.chat_id,choose(c,p,cutoffs)) for c,p in zip(chats,pools))
    atomic_json(dest/'fit.json',{'peak_mib':torch.cuda.max_memory_reserved()/2**20,'seconds':time.monotonic()-started})


if __name__=='__main__':main()
