"""Five-fold buyer-only extractive QA. Each GPU worker runs in a fresh process."""
from __future__ import annotations
import argparse, contextlib, json, math, os, re, subprocess, sys, time
os.environ.setdefault('DISABLE_SAFETENSORS_CONVERSION', '1')
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
import numpy as np
import pandas as pd
import torch
from src.neural_utils import mask_buyer_logits, freeze_word_embeddings
from src.data import load_split, NONE
from src.long_dialogue import prepare_windows, pool_windows
from src.models.encoder_qa import Batches, collate, joint_logits, marginal_loss
from src.contracts import write_stage_rows, read_stage_rows

PRESETS={'bge_m3_qa':('BAAI/bge-m3',1.5e-5), 'rubert_buyer_qa':('ai-forever/ruBert-large',1.5e-5), 'deberta_buyer_qa':('deepvk/deberta-v1-base',3e-5), 'xlmr_buyer_qa':('xlm-roberta-large',1.5e-5)}

def clean_span(s): return re.sub(r'[?\s]+$', '', s).lstrip()

def decode_window(feature, start, end, chat, width=20, top_k=40):
    owners=torch.tensor([feature.owners],device=start.device)
    logits=joint_logits(start[None,:],end[None,:],owners,width).flatten()
    prob=logits.softmax(0); none=float(prob[0]); values,indices=prob.topk(min(top_k+1,prob.numel()))
    pool={NONE:none}
    for value,index in zip(values.tolist(),indices.tolist()):
        x,delta=divmod(index,width); y=x+delta
        if x==0 or y>=len(feature.offsets) or feature.owners[x]<0 or feature.owners[x]!=feature.owners[y]: continue
        a,b=feature.offsets[x][0],feature.offsets[y][1]
        span=clean_span(feature.text[a:b])
        if span and span!=NONE and any(span in msg for msg in chat.buyers): pool[span]=pool.get(span,0.)+value
    total=sum(pool.values())
    return {k:v/total for k,v in pool.items()} if total else {NONE:1.}

def prepare(chats,tok,training,max_length=512):
    windows=list(prepare_windows(chats,tok,max_length,max_length//2,20,training=training))
    if training:
        positive=sum(c.target!=NONE for c in chats)
        reachable=sum(c.target!=NONE and bool(ws) for c,ws in zip(chats,windows))
        print(json.dumps({'offset_roundtrip_reachable':reachable,'positive_dialogues':positive,'coverage':reachable/positive if positive else 1.}),flush=True)
        for c,ws in zip(chats,windows):
            for w in ws:
                for a,b in w.gold:
                    if a:
                        assert clean_span(w.text[w.offsets[a][0]:w.offsets[b][1]])==clean_span(c.target)
    return windows

def batches(windows): return [w for group in windows for w in group]

def precision_context(preset):
    return contextlib.nullcontext() if preset == "deberta_buyer_qa" else torch.autocast("cuda",dtype=torch.bfloat16)

def predict(model, tok, chats, groups, batch_size, preset):
    flat=[]; mapping=[]
    for i,ws in enumerate(groups):
        for w in ws: flat.append(w);mapping.append(i)
    pools=[[] for _ in chats]
    model.eval()
    with torch.inference_mode(),precision_context(preset):
        for indices,features in Batches(flat,batch_size,0,shuffle=False):
            ids,mask,owners=collate(features,tok.pad_token_id)
            result=model(input_ids=ids,attention_mask=mask)
            s,e=mask_buyer_logits(result.start_logits,result.end_logits,owners,mask)
            for j,idx in enumerate(indices):
                n=len(features[j].ids);pools[mapping[idx]].append(decode_window(features[j],s[j,:n],e[j,:n],chats[mapping[idx]]))
    return [pool_windows(c,ws,40) if ws else {NONE:1.} for c,ws in zip(chats,pools)]

def worker(args):
    import bitsandbytes as bnb
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering, get_linear_schedule_with_warmup
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.manual_seed(42+args.fold); torch.cuda.reset_peak_memory_stats(); started=time.monotonic()
    name,lr=PRESETS[args.preset]; out=ROOT/'artifacts/alternative_models'/args.preset; check=args.vram_check or args.smoke_test
    dest=(Path(args.output_dir) if args.output_dir else ROOT/'artifacts/holdout_comparison'/args.preset if args.holdout else out/('checks' if check else f'fold_{args.fold}'));dest.mkdir(parents=True,exist_ok=True)
    if args.holdout:
        from src.holdout_experiment import load_holdout
        train, held = load_holdout(ROOT / 'data')
        test = [] if args.skip_test else load_split(ROOT / 'data', 'test')
    else:
        chats=load_split(ROOT/'data','train')+load_split(ROOT/'data','val'); test=load_split(ROOT/'data','test')
        fd=pd.read_parquet(ROOT/'artifacts/folds.parquet')
        if list(fd.key)!=[c.key for c in chats] or list(fd.chat_id)!=[c.chat_id for c in chats] or set(fd.fold)!=set(range(5)): raise ValueError('fold assignment mismatch')
        train=[c for c,f in zip(chats,fd.fold) if f!=args.fold]; held=[c for c,f in zip(chats,fd.fold) if f==args.fold]
    if check:
        train=sorted(train,key=lambda c:sum(len(m.text) for m in c.messages),reverse=True)[:max(4,args.micro_batch)] if args.vram_check else train[:8]
        held=held[:2];test=[]
    tokenizer=AutoTokenizer.from_pretrained(name,use_fast=True)
    model=AutoModelForQuestionAnswering.from_pretrained(name,dtype=torch.float32 if args.preset=='deberta_buyer_qa' else torch.bfloat16)
    if args.preset in ('xlmr_buyer_qa','bge_m3_qa'): freeze_word_embeddings(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.cuda(); model.train()
    tw=prepare(train,tokenizer,True,args.max_length); rows=batches(tw)
    if not rows: raise ValueError('no trainable windows')
    val=prepare(held+test,tokenizer,False,args.max_length)
    opt=bnb.optim.AdamW8bit((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=.01)
    loader=Batches(rows,args.micro_batch,42,shuffle=not check,benchmark=args.vram_check)
    updates=1 if check else math.ceil(len(loader)/args.grad_accum)*args.epochs
    scheduler=get_linear_schedule_with_warmup(opt,int(.06*updates),updates);opt.zero_grad(set_to_none=True);step=0
    for epoch in range(args.epochs):
        model.train()
        for batch_no,(_,features) in enumerate(loader):
            ids,mask,owners=collate(features,tokenizer.pad_token_id)
            with precision_context(args.preset):
                result=model(input_ids=ids,attention_mask=mask)
                start,end=mask_buyer_logits(result.start_logits,result.end_logits,owners,mask)
                logits=joint_logits(start,end,owners,20)
                loss=marginal_loss(logits,[f.gold for f in features])
            if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
            (loss/args.grad_accum).backward()
            if check and (model.qa_outputs.weight.grad is None or not any(p.grad is not None for n,p in model.named_parameters() if not n.startswith('qa_outputs.') and p.requires_grad)):
                raise RuntimeError('missing QA or backbone gradients')
            if (batch_no+1)%args.grad_accum==0 or batch_no+1==len(loader) or check:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();scheduler.step();opt.zero_grad(set_to_none=True);step+=1
                if check: break
        if check: break
        if args.holdout:
            torch.save(model.state_dict(), dest/'model.pt')
        print(json.dumps({'epoch': epoch+1, 'epochs': args.epochs, 'seconds': time.monotonic()-started}), flush=True)
    pools=predict(model,tokenizer,held+test,val,args.micro_batch,args.preset)
    peak=torch.cuda.max_memory_reserved()/2**20
    info={'preset':args.preset,'fold':args.fold,'peak_vram_mib':peak,'seconds':time.monotonic()-started,'steps':step,'max_window_tokens':max(len(row.ids) for row in rows),'micro_batch':args.micro_batch,'grad_accum':args.grad_accum,'vram_limit_mib':7680,'status':'ok' if peak<7680 else 'vram_limit_exceeded'}
    tag='vram' if args.vram_check else 'smoke' if args.smoke_test else 'fit'
    (dest/f'{tag}.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info),flush=True)
    if peak>=7680: raise RuntimeError('peak reserved VRAM exceeds 7.5 GiB')
    if check:
        write_stage_rows(dest/f'{tag}_held.jsonl',held,pools, [args.fold]*len(held));read_stage_rows(dest/f'{tag}_held.jsonl',held,[args.fold]*len(held));return
    torch.save(model.state_dict(),dest/'model.pt')
    write_stage_rows(dest/'held.jsonl',held,pools[:len(held)],[args.fold]*len(held));write_stage_rows(dest/'test.jsonl',test,pools[len(held):],[-1]*len(test))
    read_stage_rows(dest/'held.jsonl',held,[args.fold]*len(held));read_stage_rows(dest/'test.jsonl',test,[-1]*len(test))

def average_pools(pools, top_k=40):
    combined={}
    for pool in pools:
        for span,prob in pool.items(): combined[span]=combined.get(span,0.)+prob/len(pools)
    none=combined.get(NONE,0.)
    ranked=sorted(((s,p) for s,p in combined.items() if s!=NONE),key=lambda pair:(-pair[1],pair[0]))[:top_k]
    mass=sum(p for _,p in ranked)
    return {NONE:none,**{s:p*(1-none)/mass for s,p in ranked}} if mass else {NONE:1.}

def aggregate(preset):
    out=ROOT/'artifacts/alternative_models'/preset; chats=load_split(ROOT/'data','train')+load_split(ROOT/'data','val');test=load_split(ROOT/'data','test'); f=pd.read_parquet(ROOT/'artifacts/folds.parquet').fold.to_numpy()
    if not all((out/f'fold_{i}'/'held.jsonl').exists() and (out/f'fold_{i}'/'test.jsonl').exists() for i in range(5)): return
    oof=[None]*len(chats); alltest=[]
    for i in range(5):
        ids=np.flatnonzero(f==i); held=[chats[j] for j in ids]; pools=read_stage_rows(out/f'fold_{i}'/'held.jsonl',held,[i]*len(held))
        for j,p in zip(ids,pools): oof[j]=p
        alltest.append(read_stage_rows(out/f'fold_{i}'/'test.jsonl',test,[-1]*len(test)))
    avg=[]
    for i in range(len(test)):
        avg.append(average_pools([model[i] for model in alltest]))
    write_stage_rows(out/'oof.jsonl',chats,oof,f.tolist());write_stage_rows(out/'test.jsonl',test,avg,[-1]*len(test))
    read_stage_rows(out/'oof.jsonl',chats,f.tolist());read_stage_rows(out/'test.jsonl',test,[-1]*len(test))

def main():
    p=argparse.ArgumentParser();p.add_argument('--preset',choices=PRESETS,required=True);p.add_argument('--folds',default='0,1,2,3,4');p.add_argument('--resume',action='store_true');p.add_argument('--vram-check',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--micro-batch',type=int,default=2);p.add_argument('--grad-accum',type=int,default=8);p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS);p.add_argument('--fold',type=int,default=0,help=argparse.SUPPRESS);p.add_argument('--holdout',action='store_true');p.add_argument('--skip-test',action='store_true');p.add_argument('--epochs',type=int,default=3);p.add_argument('--output-dir');p.add_argument('--max-length',type=int,default=512);a=p.parse_args()
    if a.vram_check and a.smoke_test: p.error('choose only one check')
    if a.micro_batch<1 or a.grad_accum<1:p.error('batch and accumulation must be positive')
    if a.epochs < 1:p.error('epochs must be positive')
    if a.holdout and (not a.worker or a.smoke_test or a.vram_check):p.error('holdout requires --worker and a full run')
    if a.worker: worker(a);return
    folds=[int(x) for x in a.folds.split(',')]
    if not folds or len(set(folds))!=len(folds) or any(x not in range(5) for x in folds):p.error('folds must be unique integers 0..4')
    for fold in folds:
        out=ROOT/'artifacts/alternative_models'/a.preset/f'fold_{fold}'
        if a.resume and not(a.vram_check or a.smoke_test) and all((out/n).exists() for n in ['fit.json','held.jsonl','test.jsonl','model.pt']): print('Skipping completed fold',fold,flush=True);continue
        cmd=[sys.executable,__file__,'--worker','--preset',a.preset,'--fold',str(fold),'--micro-batch',str(a.micro_batch),'--grad-accum',str(a.grad_accum)]
        if a.vram_check:cmd+=['--vram-check']
        if a.smoke_test:cmd+=['--smoke-test']
        run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);print(run.stdout,flush=True)
        if run.returncode and ('out of memory' in run.stdout.lower() or 'cuda error: out of memory' in run.stdout.lower()) and a.micro_batch>1:
            cmd[cmd.index('--micro-batch')+1]=str(max(1,a.micro_batch//2));cmd[cmd.index('--grad-accum')+1]=str(a.grad_accum*2);run=subprocess.run(cmd);print('OOM retry completed',flush=True)
        if run.returncode: raise SystemExit(run.returncode)
    if not(a.vram_check or a.smoke_test): aggregate(a.preset)
if __name__=='__main__':main()
