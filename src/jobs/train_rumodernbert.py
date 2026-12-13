"""Isolated ModernBERT span and price-presence trainer, with fold-zero ablation."""
import sys
from pathlib import Path
if __package__ in (None, ''): sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import argparse, json, math, shutil, subprocess, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.data import Chat, NONE, load_split
from src.long_dialogue import collapse_media
from src.models.encoder_qa import encode, Batches, collate, joint_logits
from src.contracts import write_stage_rows, read_stage_rows
from src.checkpoints import save_weights
from src.metrics import scores
from src.postprocess import Guard, clean_span as contract_clean
from src.jobs.check_rumodernbert_offsets import MODEL, REVISION, clean_span
OUT=Path('artifacts/price_refinement/rumodernbert')

class SpanPresence(nn.Module):
    def __init__(self, base, hidden):
        super().__init__();self.base=base;self.span=nn.Linear(hidden,2);self.presence=nn.Linear(hidden,1)
    def forward(self, ids, mask):
        hidden=self.base(input_ids=ids,attention_mask=mask).last_hidden_state
        return self.span(hidden).unbind(-1),self.presence(hidden[:,0]).squeeze(-1)

def compact(chats):
    return [Chat(c.key,c.chat_id,c.vertical,collapse_media(c.messages),clean_span(c.target) if c.target not in (None,NONE) else c.target) for c in chats]

def worker(a):
    import bitsandbytes as bnb
    from transformers import AutoTokenizer, AutoModel, get_cosine_schedule_with_warmup
    from src.gpu import device_check
    device_check(); torch.manual_seed(42+a.fold);torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    chats=load_split(Path('data'),'train')+load_split(Path('data'),'val');test=load_split(Path('data'),'test')
    folds=pd.read_parquet('artifacts/folds.parquet');assert list(folds.key)==[c.key for c in chats] and list(folds.chat_id)==[c.chat_id for c in chats]
    train=[c for c,f in zip(chats,folds.fold,strict=True) if f!=a.fold];held=[c for c,f in zip(chats,folds.fold,strict=True) if f==a.fold]
    if a.vram_check: train=sorted(train,key=lambda c:sum(len(m.text) for m in c.messages),reverse=True)[:4];held=train[:2];test=[]
    if a.smoke_test: train=train[:8];held=held[:2];test=[]
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trim_offsets=False,use_fast=True)
    base=AutoModel.from_pretrained(MODEL,revision=REVISION,attn_implementation='sdpa');base.gradient_checkpointing_enable()
    model=SpanPresence(base,base.config.hidden_size).cuda()
    rows=encode(compact(train),tok,a.max_seq_len,24,trim_token_offsets=True)
    val=encode(compact(held+test),tok,a.max_seq_len,24,trim_token_offsets=True)
    # encode retains all rows when train=False; span loss is skipped for unreachable targets.
    assert len(rows)==len(train) and len(val)==len(held)+len(test)
    opt=bnb.optim.PagedAdamW8bit(model.parameters(),lr=3e-5,weight_decay=.01)
    batches=Batches(rows,a.micro_batch,42,shuffle=True);updates=math.ceil(len(batches)/a.grad_accum)*3
    if a.vram_check or a.smoke_test: updates=1
    scheduler=get_cosine_schedule_with_warmup(opt,int(.06*updates),updates)
    path=OUT/('checks' if a.smoke_test or a.vram_check else f'length_{a.max_seq_len}/fold_{a.fold}');path.mkdir(parents=True,exist_ok=True)
    weight_path=path/(f'{"smoke" if a.smoke_test else "vram"}_{a.max_seq_len}.pt' if a.smoke_test or a.vram_check else 'model.pt')
    opt.zero_grad(set_to_none=True);model.train();step=0
    for epoch in range(3):
        for n,(indices,features) in enumerate(batches):
            ids,mask,owners=collate(features,tok.pad_token_id,align=1)
            target=torch.tensor([.985 if train[i].target!=NONE else .015 for i in indices],device='cuda')
            weights=torch.tensor([1.8 if train[i].vertical=='Services' else 1. for i in indices],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                (start,end),pres=model(ids,mask)
                losses=nn.functional.binary_cross_entropy_with_logits(pres,target,reduction='none')
                legal=owners>=0
                start=start.float().masked_fill(~legal,-1e4);end=end.float().masked_fill(~legal,-1e4)
                for j,row in enumerate(features):
                    gold=[(x,y) for x,y in row.gold if x>0 and y>0]
                    if gold:
                        x,y=gold[0]; losses[j]=losses[j]+(nn.functional.cross_entropy(start[j:j+1],torch.tensor([x],device='cuda'))+nn.functional.cross_entropy(end[j:j+1],torch.tensor([y],device='cuda')))/2
                loss=(losses*weights).mean()
            (loss/a.grad_accum).backward()
            if (n+1)%a.grad_accum==0 or n+1==len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();scheduler.step();opt.zero_grad(set_to_none=True);step+=1
                if (a.vram_check or a.smoke_test) and step>=1: break
        save_weights(weight_path,model,architecture='SpanPresence',model=MODEL,revision=REVISION,fold=a.fold,epoch=epoch+1,steps=step,max_seq_len=a.max_seq_len,smoke=bool(a.smoke_test or a.vram_check))
        print(f'Saved weights: {weight_path} (epoch {epoch+1})',flush=True)
        if (a.vram_check or a.smoke_test) and step>=1: break
    model.eval();pools=[None]*len(val)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for indices,features in Batches(val,a.micro_batch,0,shuffle=False):
            ids,mask,owners=collate(features,tok.pad_token_id,align=1);(start,end),presence=model(ids,mask)
            logits=joint_logits(start,end,owners,24);logits[:,0,0]=-torch.inf
            probs=logits.flatten(1).softmax(-1);values,positions=probs.topk(min(40,probs.shape[1]),dim=1)
            for j,i in enumerate(indices):
                row=features[j]; price=float(presence[j].sigmoid());pool={NONE:1-price}
                for pos,prob in zip(positions[j].tolist(),values[j].tolist(),strict=True):
                    x,delta=divmod(pos,24);y=x+delta
                    if y>=len(row.offsets) or row.owners[x]<0: continue
                    span=clean_span(row.text[row.offsets[x][0]:row.offsets[y][1]])
                    if span and span!=NONE and contract_clean(span,Guard())==span and any(span in t for t in (held+test)[i].buyers): pool[span]=pool.get(span,0.)+price*prob
                mass=sum(v for k,v in pool.items() if k!=NONE)
                pools[i]=({NONE:1-price,**{k:price*v/mass for k,v in pool.items() if k!=NONE}} if mass else {NONE:1.})
    print(json.dumps({'fold':a.fold,'max_seq_len':a.max_seq_len,'steps':step,'peak_vram_mib':torch.cuda.max_memory_reserved()//2**20,'seconds':time.monotonic()-started}),flush=True)
    if a.vram_check or a.smoke_test:
        path=OUT/'checks'/f'{"vram" if a.vram_check else "smoke"}_{a.max_seq_len}.jsonl'
        write_stage_rows(path,held,pools[:len(held)],[a.fold]*len(held))
        read_stage_rows(path,held,[a.fold]*len(held))
        return
    path=OUT/f'length_{a.max_seq_len}'/f'fold_{a.fold}';path.mkdir(parents=True,exist_ok=True)
    write_stage_rows(path/'held.jsonl',held,pools[:len(held)],[a.fold]*len(held));write_stage_rows(path/'test.jsonl',test,pools[len(held):],[-1]*len(test))
    pred=[max(((k,v) for k,v in p.items() if k!=NONE),key=lambda x:x[1],default=(NONE,0))[0] if p[NONE]<.5 else NONE for p in pools[:len(held)]]
    metric=scores([c.target for c in held],pred,[c.vertical for c in held]);elapsed=time.monotonic()-started; metric.update(seconds=elapsed,train_dialogues_per_second=3*len(train)/elapsed,peak_vram_mib=torch.cuda.max_memory_reserved()//2**20,steps=step)
    (path/'metrics.json').write_text(json.dumps(metric,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['full','fold0_ablation','promote_remaining'],default='fold0_ablation');p.add_argument('--folds',default='0,1,2,3,4');p.add_argument('--resume',action='store_true');p.add_argument('--vram-check',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--max-seq-len',type=int,choices=[1024,2048],default=1024);p.add_argument('--micro-batch',type=int,default=2);p.add_argument('--grad-accum',type=int,default=8);p.add_argument('--worker',action='store_true');p.add_argument('--fold',type=int,default=0);a=p.parse_args()
    if a.worker:
        try: worker(a)
        except torch.cuda.OutOfMemoryError as e: print(str(e),file=sys.stderr);sys.exit(42)
        return
    if a.mode == 'full' and not (a.vram_check or a.smoke_test):
        # Compare context lengths on fold 0, then train the selected configuration.
        for mode in ('fold0_ablation', 'promote_remaining'):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], '--mode', mode], check=True)
        return
    folds=[int(x) for x in a.folds.split(',')];assert folds and len(set(folds))==len(folds) and set(folds)<=set(range(5))
    if a.vram_check or a.smoke_test: jobs=[(folds[0],a.max_seq_len)]
    elif a.mode=='fold0_ablation': jobs=[(0,1024),(0,2048)] if 0 in folds else []
    else:
        cfg=json.loads((OUT/'best_config.json').read_text())
        if cfg['Macro-F1']<.84: raise RuntimeError('fold 0 Macro-F1 below promotion threshold')
        jobs=[(f,cfg['max_seq_len']) for f in folds if f!=0]
    for fold,length in jobs:
        path=OUT/f'length_{length}'/f'fold_{fold}'
        if a.resume and not(a.vram_check or a.smoke_test) and all((path/n).exists() for n in ('metrics.json','held.jsonl','test.jsonl','model.pt')): continue
        cmd=[sys.executable,__file__,'--worker','--fold',str(fold),'--max-seq-len',str(length),'--micro-batch',str(a.micro_batch),'--grad-accum',str(a.grad_accum)]+(['--vram-check'] if a.vram_check else [])+(['--smoke-test'] if a.smoke_test else [])
        r=subprocess.run(cmd)
        if r.returncode==42 and a.micro_batch>1:
            cmd[cmd.index('--micro-batch')+1]=str(max(1,a.micro_batch//2));cmd[cmd.index('--grad-accum')+1]=str(2*a.grad_accum);r=subprocess.run(cmd)
        if r.returncode: raise RuntimeError(f'fold {fold} failed: {r.returncode}')
    if a.vram_check or a.smoke_test: return
    if a.mode=='fold0_ablation' and jobs:
        results=[(json.loads((OUT/f'length_{length}'/'fold_0'/'metrics.json').read_text()),length) for length in (1024,2048)]
        metrics,length=max(results,key=lambda x:(x[0]['Macro-F1'],-x[1]));(OUT/'best_config.json').write_text(json.dumps({'max_seq_len':length,**metrics},indent=2)+'\n');print(json.dumps({'ablations':results,'winner':length}))
    elif a.mode=='promote_remaining':
        length=cfg['max_seq_len'];dirs=[OUT/f'length_{length}'/f'fold_{f}' for f in range(5)]
        if not all(all((d/n).exists() for n in ('metrics.json','held.jsonl','test.jsonl','model.pt')) for d in dirs): return
        chats=load_split(Path('data'),'train')+load_split(Path('data'),'val');test=load_split(Path('data'),'test');f=pd.read_parquet('artifacts/folds.parquet').fold.tolist();pools={};testp=[]
        for fold,d in enumerate(dirs):
            held=[c for c,x in zip(chats,f,strict=True) if x==fold]
            pools.update({c.key:p for c,p in zip(held,read_stage_rows(d/'held.jsonl',held,[fold]*len(held)),strict=True)})
            testp.append(read_stage_rows(d/'test.jsonl',test,[-1]*len(test)))
        write_stage_rows(OUT/'oof.jsonl',chats,[pools[c.key] for c in chats],f)
        avg=[]
        for i in range(len(test)):
            merged={}
            for per in testp:
                for k,v in per[i].items():merged[k]=merged.get(k,0.)+v/5
            avg.append(merged)
        write_stage_rows(OUT/'test.jsonl',test,avg,[-1]*len(test))
if __name__=='__main__':main()
