"""Listwise ModernBERT reranker with literal, offset-pooled candidates."""
import sys
from pathlib import Path
if __package__ in (None, ''): sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import argparse, json, math, re, subprocess, time
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.data import NONE, Chat, render, load_split
from src.contracts import read_stage_rows, write_stage_rows
from src.checkpoints import save_weights
from src.candidate_features import dialogue_features, proposal_spans
from src.long_dialogue import collapse_media
from src.price_parser import parse_price
from src.jobs.check_rumodernbert_offsets import MODEL, REVISION

OUT=Path('artifacts/price_refinement/span_reranker')
BASE=Path('artifacts/ruroberta_long')
FEATS=10


def isolated_base(chats, folds, outer):
    """Existing nested stacking inner predictions exclude both outer and each training row's fold."""
    result={}
    for other in range(5):
        if other==outer: continue
        x,y=sorted((outer,other)); idx=[i for i,f in enumerate(folds) if f in (x,y)]
        pools=read_stage_rows(BASE/f'inner_{x}_{y}'/'held.jsonl',[chats[i] for i in idx],[folds[i] for i in idx])
        result.update({chats[i].key:p for i,p in zip(idx,pools,strict=True) if folds[i]==other})
    return result


def span_offsets(text, offsets, start, end):
    """Find an offset cover only when extra token characters are whitespace."""
    for i,(a,b) in enumerate(offsets):
        if not (a<=start<b) or text[a:start].strip(): continue
        for j in range(i,len(offsets)):
            c,d=offsets[j]
            if c<end<=d and not text[end:d].strip(): return i,j
    return None


def tokenized_row(chat, pool, tokenizer, max_len, additional=None):
    compact=Chat(chat.key,chat.chat_id,chat.vertical,collapse_media(chat.messages),chat.target)
    text, turns=render(compact); enc=tokenizer(text,return_offsets_mapping=True,truncation=True,max_length=max_len)
    offsets=enc['offset_mapping']; candidates=proposal_spans(chat,pool,8,hint_limit=6)
    if additional:
        existing=candidates; candidates=[]
        for span in sorted((s for s in pool if s!=NONE),key=lambda x:(-pool[x],x))[:6]:
            if span in existing and span not in candidates: candidates.append(span)
        for span in sorted(additional,key=lambda x:(-additional[x],x)):
            if span!=NONE and span not in candidates and len(candidates)<8 and any(span in t for t in chat.buyers): candidates.append(span)
        for span in existing:
            if span not in candidates and len(candidates)<8: candidates.append(span)
    parsed=[parse_price(s) for s in candidates]; mx=max((v for v in parsed if v is not None),default=None)
    ranks={s:i+1 for i,s in enumerate(sorted((s for s in pool if s!=NONE),key=lambda s:(-pool[s],s)))}
    spans=[NONE]; indices=[(0,0)]; features=[[0.]*FEATS]
    for span,value in zip(candidates,parsed,strict=True):
        location=None
        for a,b in turns:
            pos=text.find(span,a,b)
            while pos>=0:
                match=span_offsets(text,offsets,pos,pos+len(span))
                if match is not None: location=(pos,match); break
                pos=text.find(span,pos+1,b)
            if location: break
        if not location: continue
        pos,(first,last)=location
        turn=next(i for i,(a,b) in enumerate(turns) if a<=pos<b)
        messages=[m for m in compact.messages if not m.seller and m.text]; buyer=messages[turn]
        # Find the matching turn's absolute message index, including intervening sellers.
        msg_idx=[i for i,m in enumerate(compact.messages) if not m.seller and m.text][turn]
        before=text[max(0,pos-35):pos].lower(); source=buyer.text.lower()
        after=' '.join(m.text.lower() for m in compact.messages[msg_idx+1:] if m.seller)
        feature=[0.,msg_idx/max(1,len(compact.messages)-1),pool.get(span,0.),1./ranks.get(span,1000),math.log1p(max(0,value or 0)),float(value is not None and value==mx),float(bool(re.search(r'(?:-|–|\u2014|\bдо)\s*$',before))),float(bool(re.search(r'бюджет|\bдо\b',source))),float(bool(re.search(r'продам|продаю|отдам|выкуп',source))),float(bool(re.search(r'\bнет\b|не\s+(?:прод|отда|готов)|без торга|отказ',after)))]
        spans.append(span);indices.append((first,last));features.append(feature)
    return {'ids':enc['input_ids'],'spans':spans,'offsets':indices,'features':features,'target':spans.index(chat.target) if chat.target in spans else -1,'text':text}


class SpanReranker(nn.Module):
    def __init__(self, encoder, hidden, features=FEATS):
        super().__init__();self.encoder=encoder
        self.project=nn.Linear(4*hidden+features,256)
        self.attention=nn.MultiheadAttention(256,4,batch_first=True)
        self.norm=nn.LayerNorm(256);self.head=nn.Linear(256,1)
    def forward(self, ids, mask, bounds, features, candidate_mask):
        h=self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
        batch,k,_=bounds.shape; length=h.shape[1]; start=bounds[:,:,0].clamp(0,length-1); end=bounds[:,:,1].clamp(0,length-1)
        gather=lambda ix: h.gather(1,ix.unsqueeze(-1).expand(-1,-1,h.shape[-1]))
        positions=torch.arange(length,device=h.device)[None,None,:]
        inside=(positions>=start[:,:,None]) & (positions<=end[:,:,None])
        mean=torch.einsum('bkl,blh->bkh',inside.to(h.dtype),h)/inside.sum(-1,keepdim=True).clamp_min(1)
        cls=h[:,0:1,:].expand(-1,k,-1)
        x=torch.relu(self.project(torch.cat((gather(start),gather(end),mean,cls,features.to(h.dtype)),dim=-1)))
        y,_=self.attention(x,x,x,key_padding_mask=~candidate_mask,need_weights=False)
        return self.head(self.norm(x+y)).squeeze(-1).float().masked_fill(~candidate_mask,-1e4)


def batch_rows(rows,pad,device):
    n=len(rows);length=max(len(x['ids']) for x in rows);k=max(len(x['spans']) for x in rows)
    ids=torch.full((n,length),pad,dtype=torch.long);mask=torch.zeros_like(ids);bounds=torch.zeros((n,k,2),dtype=torch.long);features=torch.zeros((n,k,FEATS));valid=torch.zeros((n,k),dtype=torch.bool)
    for i,row in enumerate(rows):
        l=len(row['ids']);c=len(row['spans']);ids[i,:l]=torch.tensor(row['ids']);mask[i,:l]=1;bounds[i,:c]=torch.tensor(row['offsets']);features[i,:c]=torch.tensor(row['features']);valid[i,:c]=True
    return tuple(x.to(device) for x in (ids,mask,bounds,features,valid))


def worker(a):
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
    from src.gpu import device_check
    import bitsandbytes as bnb
    device_check();torch.manual_seed(42+a.fold);torch.cuda.reset_peak_memory_stats();start_time=time.monotonic()
    chats=load_split(Path('data'),'train')+load_split(Path('data'),'val');test=load_split(Path('data'),'test');f=pd.read_parquet('artifacts/folds.parquet')
    assert list(f.key)==[c.key for c in chats] and list(f.chat_id)==[c.chat_id for c in chats]
    folds=f.fold.tolist();oof=read_stage_rows(BASE/'oof.jsonl',chats,folds);tp=read_stage_rows(BASE/'test.jsonl',test,[-1]*len(test));safe=isolated_base(chats,folds,a.fold)
    train=[(c,safe[c.key]) for c,x in zip(chats,folds,strict=True) if x!=a.fold];held=[(c,p) for c,p,x in zip(chats,oof,folds,strict=True) if x==a.fold];testpairs=list(zip(test,tp,strict=True))
    if a.vram_check: train=sorted(train,key=lambda x:sum(len(m.text) for m in x[0].messages),reverse=True)[:4];held=train[:2];testpairs=[]
    elif a.smoke_test: train=train[:8];held=held[:2];testpairs=[]
    tokenizer=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trim_offsets=False,use_fast=True)
    modern={}
    modern_dir=Path('artifacts/price_refinement/rumodernbert')
    if not (a.vram_check or a.smoke_test) and (modern_dir/'oof.jsonl').exists() and (modern_dir/'test.jsonl').exists():
        mp=read_stage_rows(modern_dir/'oof.jsonl',chats,folds);mt=read_stage_rows(modern_dir/'test.jsonl',test,[-1]*len(test));modern={c.key:p for c,p in zip(chats+test,mp+mt,strict=True)}
    def prepare(pairs, use_modern=False):return [tokenized_row(c,p,tokenizer,a.max_seq_len,modern.get(c.key) if use_modern else None) for c,p in pairs]
    rows=prepare(train); valid=prepare(held+testpairs,True);keep=[i for i,r in enumerate(rows) if r['target']>=0]
    if not keep: raise ValueError('no reachable training labels')
    base=AutoModel.from_pretrained(MODEL,revision=REVISION,attn_implementation='sdpa');base.gradient_checkpointing_enable();model=SpanReranker(base,base.config.hidden_size).cuda()
    opt=bnb.optim.PagedAdamW8bit(model.parameters(),lr=2e-5,weight_decay=.01);keep.sort(key=lambda i:len(rows[i]['ids']));groups=[keep[i:i+a.micro_batch] for i in range(0,len(keep),a.micro_batch)]
    steps=1 if a.smoke_test or a.vram_check else 3*math.ceil(len(groups)/a.grad_accum);scheduler=get_cosine_schedule_with_warmup(opt,int(.06*steps),steps);opt.zero_grad(set_to_none=True);model.train();step=0
    dest=OUT/('checks' if a.vram_check or a.smoke_test else f'fold_{a.fold}');dest.mkdir(parents=True,exist_ok=True)
    weight_path=dest/('reranker_smoke.pt' if a.smoke_test else 'reranker_vram.pt' if a.vram_check else 'model.pt')
    for epoch in range(3):
        for bi,gidx in enumerate(np.random.default_rng(42+epoch).permutation(len(groups))):
            group=groups[gidx];batch=batch_rows([rows[i] for i in group],tokenizer.pad_token_id,'cuda');targets=torch.tensor([rows[i]['target'] for i in group],device='cuda');weights=torch.tensor([1.8 if train[i][0].vertical=='Services' else 1. for i in group],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=(nn.functional.cross_entropy(model(*batch),targets,reduction='none')*weights).mean()
            (loss/a.grad_accum).backward()
            if (bi+1)%a.grad_accum==0 or bi+1==len(groups):
                nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();scheduler.step();opt.zero_grad(set_to_none=True);step+=1
                if (a.smoke_test or a.vram_check) and step>=1:break
        save_weights(weight_path,model,architecture='SpanReranker',model=MODEL,revision=REVISION,fold=a.fold,epoch=epoch+1,steps=step,max_seq_len=a.max_seq_len,numeric_features=FEATS,smoke=bool(a.smoke_test or a.vram_check))
        print(f'Saved weights: {weight_path} (epoch {epoch+1})',flush=True)
        if (a.smoke_test or a.vram_check) and step>=1:break
    model.eval();pools=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(valid),a.micro_batch):
            rs=valid[i:i+a.micro_batch]; logits=model(*batch_rows(rs,tokenizer.pad_token_id,'cuda')).softmax(-1).cpu().tolist()
            pools.extend([{s:float(p) for s,p in zip(r['spans'],q,strict=False)} for r,q in zip(rs,logits,strict=True)])
    stats={'fold':a.fold,'steps':step,'seconds':time.monotonic()-start_time,'peak_vram_mib':torch.cuda.max_memory_reserved()//2**20,'unreachable_train':len(rows)-len(keep)};print(json.dumps(stats),flush=True)
    dest=OUT/('checks' if a.vram_check or a.smoke_test else f'fold_{a.fold}');dest.mkdir(parents=True,exist_ok=True)
    cs=[c for c,_ in held];write_stage_rows(dest/'held.jsonl',cs,pools[:len(held)],[a.fold]*len(cs));read_stage_rows(dest/'held.jsonl',cs,[a.fold]*len(cs))
    if a.vram_check or a.smoke_test:return
    ts=[c for c,_ in testpairs];write_stage_rows(dest/'test.jsonl',ts,pools[len(held):],[-1]*len(ts));read_stage_rows(dest/'test.jsonl',ts,[-1]*len(ts));(dest/'complete.json').write_text(json.dumps(stats,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--folds',default='0,1,2,3,4');p.add_argument('--resume',action='store_true');p.add_argument('--vram-check',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--max-seq-len',type=int,choices=(1024,2048),default=None);p.add_argument('--micro-batch',type=int,default=2);p.add_argument('--grad-accum',type=int,default=8);p.add_argument('--worker',action='store_true');p.add_argument('--fold',type=int,default=0);a=p.parse_args()
    if a.max_seq_len is None:
        cfg=Path('artifacts/price_refinement/rumodernbert/best_config.json');a.max_seq_len=json.loads(cfg.read_text())['max_seq_len'] if cfg.exists() else 1024
    if a.worker:
        try: worker(a)
        except torch.cuda.OutOfMemoryError as e: print(str(e),file=sys.stderr);sys.exit(42)
        return
    folds=[int(x) for x in a.folds.split(',')];assert folds and len(set(folds))==len(folds) and set(folds)<=set(range(5))
    if a.smoke_test or a.vram_check:folds=folds[:1]
    for fold in folds:
        if a.resume and not(a.vram_check or a.smoke_test) and all((OUT/f'fold_{fold}'/x).exists() for x in ('complete.json','held.jsonl','test.jsonl','model.pt')):continue
        cmd=[sys.executable,__file__,'--worker','--fold',str(fold),'--max-seq-len',str(a.max_seq_len),'--micro-batch',str(a.micro_batch),'--grad-accum',str(a.grad_accum)]+(['--vram-check'] if a.vram_check else [])+(['--smoke-test'] if a.smoke_test else [])
        r=subprocess.run(cmd)
        if r.returncode==42 and a.micro_batch>1:
            cmd[cmd.index('--micro-batch')+1]=str(max(1,a.micro_batch//2));cmd[cmd.index('--grad-accum')+1]=str(a.grad_accum*2);r=subprocess.run(cmd)
        if r.returncode:raise RuntimeError(f'fold {fold} failed with exit {r.returncode}')
    if a.smoke_test or a.vram_check:return
    if not all(all((OUT/f'fold_{f}'/n).exists() for n in ('complete.json','held.jsonl','test.jsonl','model.pt')) for f in range(5)):return
    chats=load_split(Path('data'),'train')+load_split(Path('data'),'val');test=load_split(Path('data'),'test');fs=pd.read_parquet('artifacts/folds.parquet').fold.tolist();mapping={};test_pools=[]
    for fold in range(5):
        held=[c for c,f in zip(chats,fs,strict=True) if f==fold];d=OUT/f'fold_{fold}'
        mapping.update({c.key:p for c,p in zip(held,read_stage_rows(d/'held.jsonl',held,[fold]*len(held)),strict=True)});test_pools.append(read_stage_rows(d/'test.jsonl',test,[-1]*len(test)))
    avg=[]
    for i in range(len(test)):
        pool={}
        for model in test_pools:
            for span,prob in model[i].items():pool[span]=pool.get(span,0)+prob/5
        avg.append(pool)
    write_stage_rows(OUT/'oof.jsonl',chats,[mapping[c.key] for c in chats],fs);write_stage_rows(OUT/'test.jsonl',test,avg,[-1]*len(test))
if __name__=='__main__':main()
