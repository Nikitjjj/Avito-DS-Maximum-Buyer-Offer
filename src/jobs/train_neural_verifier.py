"""Isolated five-fold dialogue-level ruRoberta price-presence verifier."""
import sys
from pathlib import Path
if __package__ in (None, ''): sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import argparse, json, os, subprocess, math
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.data import load_split, NONE
from src.long_dialogue import prepare_windows
from src.checkpoints import save_weights

MODEL='ai-forever/ruRoberta-large'; REV='5192d064ca6ac67c14c40e017ce41612e010f05f'
OUT=Path('artifacts/price_refinement/neural_verifier')

class Verifier(nn.Module):
    def __init__(self, encoder, hidden_size):
        super().__init__(); self.encoder=encoder; self.head=nn.Linear(hidden_size,1)
    def forward(self, input_ids, attention_mask, owners, n_dialogues):
        vectors=self.encoder(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state[:,0,:]
        window_logits=self.head(vectors).squeeze(-1)
        sums=window_logits.new_zeros(n_dialogues).scatter_add(0,owners,window_logits)
        counts=window_logits.new_zeros(n_dialogues).scatter_add(0,owners,torch.ones_like(window_logits))
        return sums/counts.clamp_min(1)

def collate(groups,pad,device):
    rows=[w.ids for group in groups for w in group]; width=max(map(len,rows))
    ids=torch.full((len(rows),width),pad,dtype=torch.long); mask=torch.zeros_like(ids)
    owners=[]; k=0
    for i,group in enumerate(groups):
        for w in group:
            ids[k,:len(w.ids)]=torch.tensor(w.ids);mask[k,:len(w.ids)]=1;owners.append(i);k+=1
    return ids.to(device),mask.to(device),torch.tensor(owners,device=device)

def worker(args):
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
    from src.gpu import device_check
    import bitsandbytes as bnb
    device_check(); torch.manual_seed(42+args.fold); torch.cuda.reset_peak_memory_stats()
    chats=load_split(Path('data'),'train')+load_split(Path('data'),'val'); test=load_split(Path('data'),'test')
    folds=pd.read_parquet('artifacts/folds.parquet'); assert list(folds.key)==[c.key for c in chats] and list(folds.chat_id)==[c.chat_id for c in chats]
    train=[c for c,f in zip(chats,folds.fold,strict=True) if f!=args.fold]; held=[c for c,f in zip(chats,folds.fold,strict=True) if f==args.fold]
    if args.vram_check: train=sorted(train,key=lambda c:sum(len(m.text) for m in c.messages),reverse=True)[:4]; held=train[:2]; test=[]
    if args.smoke_test: train=train[:8]; held=held[:2]; test=[]
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,cache_dir='.hf/hub',use_fast=True)
    base=AutoModel.from_pretrained(MODEL,revision=REV,cache_dir='.hf/hub',attn_implementation='sdpa')
    base.gradient_checkpointing_enable(); model=Verifier(base,base.config.hidden_size).cuda()
    train_windows=list(prepare_windows(train,tok,512,256,24)); valid_windows=list(prepare_windows(held+test,tok,512,256,24))
    opt=bnb.optim.PagedAdamW8bit(model.parameters(),lr=3e-5,weight_decay=.01)
    updates=math.ceil(math.ceil(len(train)/args.micro_batch)/args.grad_accum)*3
    if args.smoke_test or args.vram_check: updates=1
    scheduler=get_cosine_schedule_with_warmup(opt,int(.06*updates),updates)
    path=OUT/('checks' if args.smoke_test or args.vram_check else f'fold_{args.fold}');path.mkdir(parents=True,exist_ok=True)
    weight_path=path/('verifier_smoke.pt' if args.smoke_test else 'verifier_vram.pt' if args.vram_check else 'model.pt')
    model.train(); opt.zero_grad(set_to_none=True); step=0
    for epoch in range(3):
        order=np.random.default_rng(42+epoch).permutation(len(train))
        batches=[order[i:i+args.micro_batch] for i in range(0,len(order),args.micro_batch)]
        for n,ix in enumerate(batches):
            ids,mask,owners=collate([train_windows[i] for i in ix],tok.pad_token_id,'cuda')
            target=torch.tensor([.985 if train[i].target!=NONE else .015 for i in ix],device='cuda')
            weights=torch.tensor([1.8 if train[i].vertical=='Services' else 1. for i in ix],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(ids,mask,owners,len(ix)); loss=(nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')*weights).mean()
            (loss/args.grad_accum).backward()
            if (n+1)%args.grad_accum==0 or n+1==len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();scheduler.step();opt.zero_grad(set_to_none=True);step+=1
                if (args.smoke_test or args.vram_check) and step>=1: break
        save_weights(weight_path,model,architecture='Verifier',model=MODEL,revision=REV,fold=args.fold,epoch=epoch+1,steps=step,max_seq_len=512,stride=256,smoke=bool(args.smoke_test or args.vram_check))
        print(f'Saved weights: {weight_path} (epoch {epoch+1})',flush=True)
        if (args.smoke_test or args.vram_check) and step>=1: break
    model.eval(); probs=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(valid_windows),args.micro_batch):
            group=valid_windows[i:i+args.micro_batch]; ids,mask,owners=collate(group,tok.pad_token_id,'cuda');probs.extend(model(ids,mask,owners,len(group)).sigmoid().float().cpu().tolist())
    print(json.dumps({'fold':args.fold,'steps':step,'peak_vram_mib':torch.cuda.max_memory_reserved()//2**20,'max_windows':max(map(len,train_windows))}),flush=True)
    if args.smoke_test or args.vram_check: return
    pd.DataFrame({'key':[c.key for c in held],'chat_id':[c.chat_id for c in held],'fold':args.fold,'p_has_price':probs[:len(held)]}).to_parquet(path/'held.parquet',index=False)
    pd.DataFrame({'key':[c.key for c in test],'chat_id':[c.chat_id for c in test],'fold':-1,'p_has_price':probs[len(held):]}).to_parquet(path/'test.parquet',index=False)
    (path/'complete.json').write_text(json.dumps({'fold':args.fold,'steps':step})+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--folds',default='0,1,2,3,4');p.add_argument('--resume',action='store_true');p.add_argument('--vram-check',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--micro-batch',type=int,default=2);p.add_argument('--grad-accum',type=int,default=8);p.add_argument('--worker',action='store_true');p.add_argument('--fold',type=int,default=0);a=p.parse_args()
    if a.worker:
        try: worker(a)
        except torch.cuda.OutOfMemoryError as e: print(str(e),file=sys.stderr);sys.exit(42)
        return
    folds=[int(x) for x in a.folds.split(',')]; assert folds and len(set(folds))==len(folds) and set(folds)<=set(range(5))
    if a.vram_check or a.smoke_test: folds=folds[:1]
    for fold in folds:
        if a.resume and not (a.vram_check or a.smoke_test) and all((OUT/f'fold_{fold}'/n).exists() for n in ('complete.json','held.parquet','test.parquet','model.pt')): continue
        cmd=[sys.executable,__file__,'--worker','--fold',str(fold),'--micro-batch',str(a.micro_batch),'--grad-accum',str(a.grad_accum)] + (['--vram-check'] if a.vram_check else [])+(['--smoke-test'] if a.smoke_test else [])
        result=subprocess.run(cmd)
        if result.returncode==42 and a.micro_batch>1:
            cmd[cmd.index('--micro-batch')+1]=str(max(1,a.micro_batch//2));cmd[cmd.index('--grad-accum')+1]=str(a.grad_accum*2); result=subprocess.run(cmd)
        if result.returncode: raise RuntimeError(f'fold {fold} failed: {result.returncode}')
    if not (a.vram_check or a.smoke_test) and all(all((OUT/f'fold_{f}'/n).exists() for n in ('complete.json','held.parquet','test.parquet','model.pt')) for f in range(5)):
        chats=load_split(Path('data'),'train')+load_split(Path('data'),'val');test=load_split(Path('data'),'test')
        held=pd.concat([pd.read_parquet(OUT/f'fold_{f}'/'held.parquet') for f in range(5)]).set_index('key').loc[[c.key for c in chats]].reset_index()
        tp=[pd.read_parquet(OUT/f'fold_{f}'/'test.parquet').set_index('key').loc[[c.key for c in test]] for f in range(5)]
        result=tp[0].reset_index();result['p_has_price']=np.mean([x.p_has_price.to_numpy() for x in tp],axis=0)
        held.to_parquet(OUT/'oof.parquet',index=False);result.to_parquet(OUT/'test.parquet',index=False)
        # nested stacking candidate pools provide span proposals; this binary model changes only presence mass.
        from src.contracts import read_stage_rows, write_stage_rows
        folds=pd.read_parquet('artifacts/folds.parquet').fold.tolist()
        def rescale(pool, probability):
            candidates={k:v for k,v in pool.items() if k!=NONE}; total=sum(candidates.values())
            if not total: return {NONE:1.}
            return {NONE:1-float(probability),**{k:float(probability)*v/total for k,v in candidates.items()}}
        for name,cs,fs,probs in [('oof',chats,folds,held.p_has_price),('test',test,[-1]*len(test),result.p_has_price)]:
            source=read_stage_rows(Path('artifacts/ruroberta_long')/(name+'.jsonl'),cs,fs)
            write_stage_rows(OUT/(name+'.jsonl'),cs,[rescale(p,q) for p,q in zip(source,probs,strict=True)],fs)
        (OUT/'contract.json').write_text(json.dumps({'candidate_source':'artifacts/ruroberta_long','presence_source':'neural_verifier','note':'Candidate distributions reuse ruRoberta span proposals; binary outputs are in parquet.'},indent=2)+'\n')
if __name__=='__main__': main()
