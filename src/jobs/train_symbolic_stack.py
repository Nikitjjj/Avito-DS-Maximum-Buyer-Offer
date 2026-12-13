"""price refinement finalist evaluation and fold-isolated symbolic candidate stack.

Only label-independent parser features enter the trainable stack. Other model OOF
features are intentionally excluded: they lack predictions excluding both the
stacking outer fold and its inner selection fold. Fixed blends remain eligible.
"""
import sys
from pathlib import Path
if __package__ in (None, ''):sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import argparse, json, pickle, subprocess, time, importlib.util
import numpy as np
import pandas as pd
import torch
from torch import nn
from src.data import NONE, VERTICALS, load_split
from src.contracts import read_stage_rows, write_stage_rows
from src.checkpoints import atomic_torch_save, save_native_model
from src.candidate_features import dialogue_features
from src.candidate_stacking import candidate_matrix, distributions
from src.metrics import counts, scores
from src.postprocess import choose
from src.validation import write_submission

ROOT=Path('artifacts/price_refinement'); OUT=ROOT/'stacking'; REPORT=Path('artifacts/price_refinement/reports');BASE=Path('artifacts/ruroberta_long')
CONFIGS=[{'depth':d,'width':w,'dropout':drop,'services_weight':sw,'loss':loss,'periodic':periodic} for d,w,drop,sw,loss,periodic in [
 (2,128,.1,1.,'binary',False),(2,256,.2,1.8,'listwise',False),(3,128,.1,1.8,'binary',False),(3,256,.2,1.,'listwise',False),(4,128,.1,1.8,'listwise',False),
 (2,512,.2,1.,'binary',False),(3,512,.1,1.8,'listwise',False),(4,256,.2,1.,'binary',False),(2,128,.3,1.8,'listwise',False),(3,256,.3,1.8,'binary',False),
 (4,512,.2,1.,'listwise',False),(2,256,.1,1.8,'binary',True),(3,128,.2,1.,'listwise',True),(3,256,.1,1.8,'listwise',True),(4,128,.3,1.,'binary',True)]]

def backend():
    if importlib.util.find_spec('tabpack') is None:return 'native_pytorch_gpu (tabpack not installed)'
    try:
        import tabpack
        return 'native_pytorch_gpu (tabpack API compatibility not verified)'
    except Exception as e:return f'native_pytorch_gpu (tabpack import failed: {type(e).__name__})'

def gate_legacy(vertical,source,value):
    return 0. if vertical=='Services' and source in {'xlm_roberta','rubert','ruelectra','marked_cross'} else value

def select_finalist(scores_by_name):
    if not scores_by_name or any(not np.isfinite(v) for v in scores_by_name.values()):raise ValueError('finite scores required')
    return max(sorted(scores_by_name),key=lambda k:scores_by_name[k])

class MLP(nn.Module):
    def __init__(self,n,cfg):
        super().__init__();self.periodic=cfg['periodic'];dim=n*3 if self.periodic else n; layers=[]
        for _ in range(cfg['depth']):layers.extend((nn.Linear(dim,cfg['width']),nn.ReLU(),nn.Dropout(cfg['dropout'])));dim=cfg['width']
        layers.append(nn.Linear(dim,1));self.net=nn.Sequential(*layers)
    def forward(self,x):
        if self.periodic:x=torch.cat([x,torch.sin(x),torch.cos(x)],-1)
        return self.net(x).squeeze(-1)

class PackedSweep(nn.Module):
    def __init__(self,n,configs):
        super().__init__();self.models=nn.ModuleList([MLP(n,c) for c in configs])
    def forward(self,x):return torch.stack([m(x) for m in self.models])

def group_padded(matrix, device):
    n=len(matrix.chats); sizes=np.diff(np.r_[0,matrix.ends]); width=int(max(sizes)); x=np.zeros((n,width,matrix.x.shape[1]),np.float32);mask=np.zeros((n,width),bool);target=np.full(n,-1,np.int64)
    start=0
    for i,size in enumerate(sizes):
        x[i,:size]=matrix.x[start:start+size];mask[i,:size]=True;hit=np.flatnonzero(matrix.gold[start:start+size]);target[i]=hit[0] if len(hit) else -1;start+=size
    return (torch.tensor(x,device=device),torch.tensor(mask,device=device),torch.tensor(target,device=device))

def fit_sweep(train,held,configs,*,seed=42,epochs=3,batch_size=128,grad_accum=1,device='cuda',extra_view=None,save_path=None):
    """Jointly train multiple independent MLPs and return grouped probabilities."""
    torch.manual_seed(seed);tx,tm,ty=group_padded(train,device);vx,vm,_=group_padded(held,device)
    # Feature scaling is learned only on the fitting partition.
    mean=tx[tm].mean(0);std=tx[tm].std(0).clamp_min(.1);tx=((tx-mean)/std).clamp(-10,10);vx=((vx-mean)/std).clamp(-10,10)
    model=PackedSweep(tx.shape[-1],configs).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    valid=torch.nonzero(ty>=0).flatten();vertical=torch.tensor([c.vertical=='Services' for c in train.chats],device=device)
    for epoch in range(epochs):
        model.train();order=valid[torch.randperm(len(valid),device=device)]
        batches=order.split(batch_size); opt.zero_grad(set_to_none=True)
        for bi,ids in enumerate(batches):
            logits=model(tx[ids]).masked_fill(~tm[ids].unsqueeze(0),-1e4);loss=0
            for j,cfg in enumerate(configs):
                weights=1+(cfg['services_weight']-1)*vertical[ids].float()
                if cfg['loss']=='listwise':per=nn.functional.cross_entropy(logits[j],ty[ids],reduction='none')
                else:
                    target=nn.functional.one_hot(ty[ids],num_classes=logits.shape[-1]).float();per=(nn.functional.binary_cross_entropy_with_logits(logits[j],target,reduction='none')*tm[ids]).sum(-1)/tm[ids].sum(-1)
                loss=loss+(per*weights).mean()
            (loss/grad_accum).backward()
            if (bi+1)%grad_accum==0 or bi+1==len(batches): opt.step();opt.zero_grad(set_to_none=True)
    if save_path is not None:
        atomic_torch_save(save_path,{'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},'configs':configs,'n_features':tx.shape[-1],'mean':mean.detach().cpu(),'std':std.detach().cpu(),'architecture':'PackedSweep'})
    model.eval()
    def predict(matrix,x,mask):
        with torch.no_grad():probs=model(x).masked_fill(~mask.unsqueeze(0),-1e4).softmax(-1).cpu().numpy()
        return [[dict(zip(spans,probs[j,i,:len(spans)].tolist(),strict=True)) for i,spans in enumerate(matrix.spans)] for j in range(len(configs))]
    result=predict(held,vx,vm)
    if extra_view is None:return result
    ex,em,_=group_padded(extra_view,device);ex=((ex-mean)/std).clamp(-10,10)
    return result,predict(extra_view,ex,em)

def pool_argmax(pool):return max(pool,key=pool.get)
def metric(chats,pools):return scores([c.target for c in chats],[pool_argmax(p) for p in pools],[c.vertical for c in chats])['Macro-F1']

def tree_fit(name, train, views, *, smoke=False, save_path=None):
    sizes=np.diff(np.r_[0,train.ends]);weights=np.repeat([1.8 if c.vertical=='Services' else 1. for c in train.chats],sizes)
    if name=='lgbm':
        import lightgbm as lgb
        model=lgb.LGBMClassifier(n_estimators=3 if smoke else 350,learning_rate=.05,num_leaves=31,n_jobs=3,verbosity=-1,random_state=42)
    else:
        from catboost import CatBoostClassifier
        model=CatBoostClassifier(iterations=3 if smoke else 350,depth=6,learning_rate=.06,verbose=False,thread_count=3,allow_writing_files=False,random_seed=42)
    model.fit(train.x,train.gold,sample_weight=weights)
    if save_path is not None:
        save_native_model(save_path, model.booster_.save_model if name=='lgbm' else model.save_model)
    result=[]
    for view in views:
        p=np.clip(model.predict_proba(view.x)[:,1],1e-7,1-1e-7);result.append(distributions(view,np.log(p/(1-p))))
    return result

def fold_worker(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable for native sweep')
    torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    matrix_path=OUT/('check_matrix.pkl' if a.smoke_test or a.vram_check else 'matrix.pkl')
    with matrix_path.open('rb') as h: allmat,testmat,fs=pickle.load(h)
    fs=np.asarray(fs);fit=np.flatnonzero(fs!=a.fold);held=np.flatnonzero(fs==a.fold)
    if a.smoke_test or a.vram_check:fit=fit[:120];held=held[:30];testmat=testmat.take(range(min(20,len(testmat.chats))))
    # Inner selection uses only dialogue-derived features, independent of all labels in held partitions.
    innerfolds=sorted(set(fs[fit])); halves=[set(innerfolds[::2]),set(innerfolds[1::2])];loss=np.zeros(len(CONFIGS));cnt=0
    for part in halves:
        tr=[i for i in fit if fs[i] not in part];va=[i for i in fit if fs[i] in part]
        if not tr or not va:continue
        pred=fit_sweep(allmat.take(tr),allmat.take(va),CONFIGS,seed=42+a.fold,epochs=1 if a.smoke_test or a.vram_check else 3,batch_size=a.micro_batch,grad_accum=a.grad_accum)
        for j,pools in enumerate(pred):loss[j]+=metric([allmat.chats[i] for i in va],pools)
        cnt+=1
    if not cnt:raise ValueError('inner selection had no disjoint folds')
    top=np.argsort(-loss)[:3];configs=[CONFIGS[i] for i in top]
    training=allmat.take(fit);heldmat=allmat.take(held)
    dest=OUT/('checks' if a.smoke_test or a.vram_check else f'fold_{a.fold}');dest.mkdir(parents=True,exist_ok=True)
    sweep,sweep_test=fit_sweep(training,heldmat,configs,seed=100+a.fold,epochs=1 if a.smoke_test or a.vram_check else 3,batch_size=a.micro_batch,grad_accum=a.grad_accum,extra_view=testmat,save_path=dest/'multi_mlp.pt')
    def avg(pred):
        return [{k:sum(p[i].get(k,0) for p in pred)/len(pred) for k in pred[0][i]} for i in range(len(pred[0]))]
    results={'multi_mlp':(avg(sweep),avg(sweep_test))}
    for kind in ('lgbm','catboost'):
        try:results[kind]=tree_fit(kind,training,[heldmat,testmat],smoke=a.smoke_test or a.vram_check,save_path=dest/('lgbm.txt' if kind=='lgbm' else 'catboost.cbm'))
        except Exception as e:print(f'{kind} failed: {e}',flush=True)
    dest=OUT/('checks' if a.smoke_test or a.vram_check else f'fold_{a.fold}');dest.mkdir(parents=True,exist_ok=True)
    for name,(hp,tp) in results.items():
        write_stage_rows(dest/f'{name}_held.jsonl',heldmat.chats,hp,[a.fold]*len(hp));write_stage_rows(dest/f'{name}_test.jsonl',testmat.chats,tp,[-1]*len(tp))
    stats={'backend':backend(),'inner_scores':(loss/max(cnt,1)).tolist(),'top_config_indices':top.tolist(),'seconds':time.monotonic()-t,'peak_vram_mib':torch.cuda.max_memory_reserved()//2**20,'models':list(results)};(dest/'complete.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats),flush=True)

def choose_base(chats,pools,fs,metrics):
    return [choose(c,p,metrics['nested_thresholds'][str(f)]) for c,p,f in zip(chats,pools,fs,strict=True)]

def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--smoke-test',action='store_true');p.add_argument('--vram-check',action='store_true');p.add_argument('--promote-submission',action='store_true');p.add_argument('--worker',action='store_true');p.add_argument('--fold',type=int,default=0);p.add_argument('--folds',default='0,1,2,3,4');p.add_argument('--micro-batch',type=int,default=128);p.add_argument('--grad-accum',type=int,default=1);a=p.parse_args()
    if a.worker:
        try: fold_worker(a)
        except torch.cuda.OutOfMemoryError as e: print(str(e),file=sys.stderr);sys.exit(42)
        return
    OUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    chats=load_split(Path('data'),'train')+load_split(Path('data'),'val');test=load_split(Path('data'),'test');frame=pd.read_parquet('artifacts/folds.parquet');fs=frame.fold.tolist();assert list(frame.key)==[c.key for c in chats] and list(frame.chat_id)==[c.chat_id for c in chats]
    sources={'ruroberta_long':BASE};excluded={}
    for name in ('cpu_presence','neural_verifier','rumodernbert','span_reranker'):
        d=ROOT/name
        if all((d/f).exists() for f in ('oof.jsonl','test.jsonl')):sources[name]=d
    pools={}
    for name,d in sources.items():
        try:pools[name]=(read_stage_rows(d/'oof.jsonl',chats,fs),read_stage_rows(d/'test.jsonl',test,[-1]*len(test)))
        except Exception as e:excluded[name]=str(e)
    if 'ruroberta_long' not in pools:raise ValueError('verified baseline unavailable')
    # The optional models lack triple-excluded predictions needed for honest inner selection.
    for name in pools:
        if name!='ruroberta_long':excluded[name]='eligible for fixed blend or Level-1; excluded from trainable stack due to missing inner-fold provenance'
    metrics=json.loads((BASE/'metrics.json').read_text()); candidates={};test_predictions={}
    candidates['ruroberta_long']=choose_base(chats,pools['ruroberta_long'][0],fs,metrics)
    cuts={v:float(np.mean([x[v] for x in metrics['nested_thresholds'].values()])) for v in VERTICALS}
    test_predictions['ruroberta_long']=[choose(c,p,cuts) for c,p in zip(test,pools['ruroberta_long'][1],strict=True)]
    for name in ('rumodernbert','span_reranker'):
        if name in pools:
            candidates[name]=[pool_argmax(p) for p in pools[name][0]];test_predictions[name]=[pool_argmax(p) for p in pools[name][1]]
    for name in ('cpu_presence','neural_verifier','span_reranker'):
        if name not in pools:continue
        # Fixed probability blend: no label-based parameter fitting.
        blended=[]
        for partition in (0,1):
            blended.append([{k:.75*left.get(k,0)+.25*right.get(k,0) for k in left.keys()|right.keys()} for left,right in zip(pools['ruroberta_long'][partition],pools[name][partition],strict=True)])
        label='blend_'+name;candidates[label]=choose_base(chats,blended[0],fs,metrics);test_predictions[label]=[choose(c,p,cuts) for c,p in zip(test,blended[1],strict=True)]
    if all(name in pools for name in ('neural_verifier','span_reranker')):
        blended=[]
        for partition in (0,1):
            rows=[]
            for base,verifier,ranker in zip(pools['ruroberta_long'][partition],pools['neural_verifier'][partition],pools['span_reranker'][partition],strict=True):
                rows.append({k:.5*base.get(k,0)+.25*verifier.get(k,0)+.25*ranker.get(k,0) for k in base.keys()|verifier.keys()|ranker.keys()})
            blended.append(rows)
        candidates['blend_neural_reranker']=choose_base(chats,blended[0],fs,metrics);test_predictions['blend_neural_reranker']=[choose(c,p,cuts) for c,p in zip(test,blended[1],strict=True)]
    # Parser features and candidates are label-independent, allowing genuine inner cross-fitting.
    try:
        if not (a.resume and (OUT/'matrix.pkl').exists()) or a.smoke_test or a.vram_check:
            if a.smoke_test or a.vram_check:
                idx=[i for fold in range(5) for i in [j for j,f in enumerate(fs) if f==fold][:60]]; subset=[chats[i] for i in idx]; subset_folds=[fs[i] for i in idx]; subset_test=test[:40]
            else: subset=chats;subset_folds=fs;subset_test=test
            features={c.key:dialogue_features(c) for c in subset+subset_test}
            allmat=candidate_matrix(subset,features,[],None);testmat=candidate_matrix(subset_test,features,[],None)
            matrix_path=OUT/('check_matrix.pkl' if a.smoke_test or a.vram_check else 'matrix.pkl')
            with matrix_path.open('wb') as h:pickle.dump((allmat,testmat,subset_folds),h)
        folds=[int(x) for x in a.folds.split(',')];assert folds and len(set(folds))==len(folds) and set(folds)<=set(range(5))
        if a.smoke_test or a.vram_check:folds=folds[:1]
        for fold in folds:
            dest=OUT/f'fold_{fold}'
            if a.resume and not(a.smoke_test or a.vram_check) and (dest/'complete.json').exists():
                saved=json.loads((dest/'complete.json').read_text()); names={'multi_mlp':'multi_mlp.pt','lgbm':'lgbm.txt','catboost':'catboost.cbm'}
                if all((dest/names[name]).exists() and (dest/f'{name}_held.jsonl').exists() and (dest/f'{name}_test.jsonl').exists() for name in saved['models']):continue
            cmd=[sys.executable,__file__,'--worker','--fold',str(fold),'--micro-batch',str(a.micro_batch),'--grad-accum',str(a.grad_accum)]+(['--smoke-test'] if a.smoke_test else [])+(['--vram-check'] if a.vram_check else [])
            run=subprocess.run(cmd)
            if run.returncode==42 and a.micro_batch>1:
                cmd[cmd.index('--micro-batch')+1]=str(max(1,a.micro_batch//2));cmd[cmd.index('--grad-accum')+1]=str(a.grad_accum*2);run=subprocess.run(cmd)
            if run.returncode:raise RuntimeError(f'stack fold {fold}: exit {run.returncode}')
        if not (a.smoke_test or a.vram_check):
            meta_pools={}
            for name in ('multi_mlp','lgbm','catboost'):
                dirs=[OUT/f'fold_{f}' for f in range(5)]
                if not all((d/f'{name}_held.jsonl').exists() and (d/f'{name}_test.jsonl').exists() for d in dirs):continue
                mapping={};tests=[]
                for fold,d in enumerate(dirs):
                    held=[c for c,f in zip(chats,fs,strict=True) if f==fold];mapping.update({c.key:p for c,p in zip(held,read_stage_rows(d/f'{name}_held.jsonl',held,[fold]*len(held)),strict=True)});tests.append(read_stage_rows(d/f'{name}_test.jsonl',test,[-1]*len(test)))
                oof=[mapping[c.key] for c in chats];tp=[]
                for i in range(len(test)):
                    merged={}
                    for model in tests:
                        for k,v in model[i].items():merged[k]=merged.get(k,0)+v/5
                    tp.append(merged)
                write_stage_rows(OUT/f'{name}_oof.jsonl',chats,oof,fs);write_stage_rows(OUT/f'{name}_test.jsonl',test,tp,[-1]*len(test));candidates[name]=[pool_argmax(p) for p in oof];test_predictions[name]=[pool_argmax(p) for p in tp];meta_pools[name]=(oof,tp)
            if len(meta_pools)>=2:
                blended=[]
                for partition in (0,1):
                    models=[pair[partition] for pair in meta_pools.values()]; merged=[]
                    for group in zip(*models,strict=True):
                        pool={}
                        for item in group:
                            for k,v in item.items():pool[k]=pool.get(k,0.)+v/len(group)
                        merged.append(pool)
                    blended.append(merged)
                candidates['meta_blend']=[pool_argmax(p) for p in blended[0]];test_predictions['meta_blend']=[pool_argmax(p) for p in blended[1]]
    except Exception as e:excluded['trainable_stack_failure']=str(e);print(f'Stacking failed; using eligible Level-1: {e}',flush=True)
    results=[]
    for name,pred in candidates.items():
        score=scores([c.target for c in chats],pred,[c.vertical for c in chats]);row={'model':name,'Macro-F1':score['Macro-F1'],**{f'F1_{v}':score[v] for v in VERTICALS}}
        for v in VERTICALS:
            cs=[(c,p) for c,p in zip(chats,pred,strict=True) if c.vertical==v];cnt=counts([c.target for c,_ in cs],[p for _,p in cs]);row.update({f'{v}_P':cnt.predicted,f'{v}_T':cnt.true,f'{v}_C':cnt.correct})
        fold_stats=[]
        for fold in range(5):
            path=OUT/f'fold_{fold}'/'complete.json'
            if name in ('multi_mlp','lgbm','catboost','meta_blend') and path.exists():fold_stats.append(json.loads(path.read_text()))
        row['runtime_seconds']=sum(z.get('seconds',0) for z in fold_stats) if fold_stats else (metrics.get('train_seconds') if name=='ruroberta_long' else None)
        row['peak_vram_mib']=max((z.get('peak_vram_mib',0) for z in fold_stats),default=(metrics.get('peak_vram_mib') if name=='ruroberta_long' else None))
        row['backend']=backend() if name in ('multi_mlp','meta_blend') else name
        results.append(row)
    winner=select_finalist({x['model']:x['Macro-F1'] for x in results})
    if not(a.smoke_test or a.vram_check):
        write_submission(ROOT/'answer.csv',test,test_predictions[winner],exact_buyer=True)
        if a.promote_submission:write_submission(Path('answer.csv'),test,test_predictions[winner],exact_buyer=True)
        pd.DataFrame(results).to_csv(REPORT/'experiments.csv',index=False)
        (REPORT/'summary.md').write_text('# Price refinement results\n\n'+f'Winner: {winner}\n\nBackend: {backend()}\n\nTrainable stack: label-independent symbolic features only; model OOF features were excluded to preserve nested isolation.\n\n'+json.dumps({'excluded':excluded,'results':results},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'winner':winner,'backend':backend(),'excluded':excluded,'results':results},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
