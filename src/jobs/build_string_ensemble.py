from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from src.data import load_split, VERTICALS
from src.metrics import scores, counts
from src.unit_postproc import extend_unit
from src.neural_utils import discover_completed_models
from src.contracts import read_stage_rows
from src.validation import write_submission
import hashlib

ROOT=Path(__file__).resolve().parents[2]
NAMES=['ruroberta_long','rumodernbert','span_reranker','neural_verifier','cpu_presence']
PATHS=[ROOT/'artifacts/ruroberta_long', *[ROOT/'artifacts/price_refinement'/x for x in NAMES[1:]]]
PRIOR=np.array([.65,.08,.22,.04,.01])
def clean_span(s): return re.sub(r'[?\s]+$', '', s).lstrip()
def normalize(row):
    d={'NONE':float(row['none_prob'])}
    for c in row['candidates']:
        s=clean_span(c['span']) or 'NONE'; d[s]=d.get(s,0)+float(c['prob'])
    total=sum(d.values())
    if not np.isfinite(total) or total<=0 or min(d.values())<0: raise ValueError('invalid probability')
    return {k:v/total for k,v in d.items()}
def fuse(pools, presence, weights, mode):
    scores={}; none=0.
    for pool,w in zip(pools,weights[:3]):
        for s,p in pool.items():
            if s=='NONE': none+=w*p
            else: scores[s]=scores.get(s,0)+w*p
    if mode=='A':
        none+=sum(w*(1-p) for w,p in zip(weights[3:],presence))
        total=sum(scores.values())+none; return {**{s:p/total for s,p in scores.items()},'NONE':none/total}
    gate=sum(weights[i]*(1-pools[i].get('NONE',0)) for i in range(3))+sum(w*p for w,p in zip(weights[3:],presence))
    gate/=sum(weights); total=sum(scores.values())
    return {**({s:gate*p/total for s,p in scores.items()} if total else {}),'NONE':1-gate}

def read_inputs(chats, split):
    data=[]
    for i,path in enumerate(PATHS):
        if i<3:
            with (path/f'{split}.jsonl').open() as f: rows=[json.loads(x) for x in f]
        else: rows=pd.read_parquet(path/f'{split}.parquet').to_dict('records')
        bykey={r['key']:r for r in rows}
        if len(bykey)!=len(chats): raise ValueError(f'{path} row count')
        ordered=[]
        for c in chats:
            r=bykey[c.key]
            if str(r['chat_id'])!=c.chat_id: raise ValueError('id mismatch')
            ordered.append(normalize(r) if i<3 else float(r['p_has_price']))
        data.append(ordered)
    return data

def prepare(data, n_span=3):
    from scipy.sparse import csr_matrix
    n=len(data[0]); strings=[]; rr=[]; cc=[]; vals=[[] for _ in range(n_span)]; none=np.zeros((n,n_span)); offset=0
    # One sparse row per dialogue, columns are global unique dialogue-local candidates.
    for i in range(n):
        keys=set().union(*(set(data[j][i]) for j in range(n_span)))-{'NONE'}
        keys=sorted(keys); strings.extend(keys)
        for j in range(n_span): none[i,j]=data[j][i].get('NONE',0)
        for k,s in enumerate(keys):
            rr.append(i); cc.append(offset+k)
            for j in range(n_span): vals[j].append(data[j][i].get(s,0))
        offset+=len(keys)
    mats=[csr_matrix((v,(rr,cc)),shape=(n,offset)) for v in vals]
    return mats,none,np.array(data[n_span:]).T,strings

def evaluate_weights(prep,w,mode):
    mats,none,pres,strings=prep
    mat=sum((m*w[i] for i,m in enumerate(mats)),start=mats[0]*0)
    top=np.asarray(mat.max(axis=1).toarray()).ravel(); ix=np.asarray(mat.argmax(axis=1)).ravel()
    has=np.asarray(mat.getnnz(axis=1)).ravel()>0
    words=np.array([strings[j] if ok else 'NONE' for j,ok in zip(ix,has)],dtype=object)
    n_span=len(mats)
    if mode=='A':
        top=top/(sum(w[:n_span])+(1-pres)@w[n_span:])
    if mode=='B':
        gate=(1-none)@w[:n_span]+pres@w[n_span:]
        mass=(1-none)@w[:n_span]
        top=np.divide(top*gate,mass,out=np.zeros_like(top),where=mass>0)
    return words,top

def tune_threshold(words, top, gold, mask):
    # Exact F1-optimal threshold on the supplied training mask; no held-out labels enter.
    idx=np.flatnonzero(mask); order=idx[np.argsort(-top[idx],kind='stable')]
    p=top[order]; correct=(words[order]==gold[order]) & (gold[order]!='NONE') & (words[order]!='NONE')
    cs=np.cumsum(correct); true=np.count_nonzero(gold[idx]!='NONE')
    ends=np.r_[np.flatnonzero(p[:-1]!=p[1:]),len(p)-1] if len(p) else np.array([],int)
    f=2*cs[ends]/(ends+1+true) if len(ends) else []
    if len(ends)==0 or max(f)==0: return 1.000001,0.
    k=ends[np.argmax(f)]; return float(p[k]),float(max(f))

def cross_fit(folds, verticals, gold, cache, weights, per_vertical=False, prior=PRIOR):
    n=len(folds); pred=np.empty(n,object); policies=[]
    for fold in range(5):
        train=folds!=fold; held=~train; thresholds={}; chosen={}
        if not per_vertical:
            objectives=[]
            for i,w in enumerate(weights):
                val=np.mean([tune_threshold(*cache[i],gold,train & (verticals==v))[1] for v in VERTICALS])
                objectives.append(val-.006*np.sum((w-prior)**2))
            global_i=int(np.argmax(objectives))
        for v in VERTICALS:
            mask=train & (verticals==v)
            if per_vertical:
                objectives=[tune_threshold(*cache[i],gold,mask)[1]-(.07 if v=='Services' else .025)*np.sum((w-prior)**2) for i,w in enumerate(weights)]
                wi=int(np.argmax(objectives))
            else: wi=global_i
            tau,_=tune_threshold(*cache[wi],gold,mask); chosen[v]=wi; thresholds[v]=tau
            word,top=cache[wi]; select=held & (verticals==v)
            pred[select]=np.where(top[select]>=tau,word[select],'NONE')
        policies.append({'fold':fold,'weights':{v:weights[chosen[v]].tolist() for v in VERTICALS},'thresholds':thresholds})
    return pred,policies

def report_row(name,gold,pred,verticals):
    sc=scores(gold,pred,verticals); m=verticals=='Services'; c=counts(gold[m],pred[m]); return {'model':name,**sc,'Services_P':c.predicted,'Services_T':c.true,'Services_C':c.correct}

def fixed_distribution(data, i):
    return fuse([data[j][i] for j in range(3)], [data[j][i] for j in (3,4)], [.55,.10,.20,.10,.05], 'A')

def architecture_pools(data, extra):
    # Each span architecture receives equal mass; the two ruRoBERTa-derived
    # heads share one family. Presence models keep the fixed ensemble 0.10/0.05 weights.
    families=[[(0,.55/.75),(2,.20/.75)],[(1,1.)]]
    n_families=len(families)+len(extra); result=[]
    for i in range(len(data[0])):
        pool={'NONE':.10*(1-data[3][i])+.05*(1-data[4][i])}
        for family in families:
            for model,within in family:
                for span,p in data[model][i].items(): pool[span]=pool.get(span,0.)+.85/n_families*within*p
        for rows in extra.values():
            for span,p in rows[i].items():pool[span]=pool.get(span,0.)+.85/n_families*p
        total=sum(pool.values());result.append({s:p/total for s,p in pool.items()})
    return result

def pool_predictions(pools):
    return np.array([max(p,key=p.get) for p in pools],dtype=object)

def read_extra(discovered,chats,test,folds):
    oof={};tests={}
    for name,path in discovered.items():
        # Full contract checks include keys, IDs, fold assignment and grounding.
        oof[name]=read_stage_rows(path/'oof.jsonl',chats,folds.tolist())
        tests[name]=read_stage_rows(path/'test.jsonl',test,[-1]*len(test))
    return oof,tests

def probe_scores(chats, baseline, qwen, mix=.25):
    base=[];combined=[];single=[]
    for chat,b,q in zip(chats,baseline,qwen,strict=True):
        p={s:(1-mix)*b.get(s,0.)+mix*q.get(s,0.) for s in set(b)|set(q)}
        def select(pool, suffix):
            value=max(pool,key=pool.get)
            return extend_unit(value,chat.messages,'A') if suffix and value!='NONE' else value
        base.append(select(b,True));combined.append(select(p,True));single.append(select(q,False))
    gold=[c.target for c in chats];v=[c.vertical for c in chats]
    base_scores=scores(gold,base,v); new_scores=scores(gold,combined,v); q_scores=scores(gold,single,v)
    return {'qwen':q_scores,'baseline':base_scores,'combined':new_scores,'macro_f1_lift':new_scores['Macro-F1']-base_scores['Macro-F1'],'qwen_weight':mix,'rows':len(chats)}

def run_probe():
    chats=load_split(ROOT/'data','train')+load_split(ROOT/'data','val')
    folds=pd.read_parquet(ROOT/'artifacts/folds.parquet').set_index('key');held=[c for c in chats if int(folds.loc[c.key,'fold'])==0]
    path=ROOT/'artifacts/alternative_models/qwen25_3b_lora/fold_0/held.jsonl'
    qwen=read_stage_rows(path,held,[0]*len(held));data=read_inputs(chats,'oof'); indices=[i for i,c in enumerate(chats) if int(folds.loc[c.key,'fold'])==0]
    baseline=[fixed_distribution(data,i) for i in indices]
    result=probe_scores(held,baseline,qwen);result['qwen_held_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    dest=ROOT/'artifacts/string_ensemble/reports';dest.mkdir(parents=True,exist_ok=True)
    (dest/'fold0_probe.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--promote-submission',action='store_true');p.add_argument('--fold0-probe',action='store_true'); args=p.parse_args()
    if args.fold0_probe: run_probe();return
    out=ROOT/'artifacts/alternative_models'; report=ROOT/'artifacts/string_ensemble/reports';out.mkdir(parents=True,exist_ok=True); report.mkdir(parents=True,exist_ok=True)
    chats=load_split(ROOT/'data','train')+load_split(ROOT/'data','val'); test=load_split(ROOT/'data','test')
    folds_df=pd.read_parquet(ROOT/'artifacts/folds.parquet').set_index('key'); folds=np.array([int(folds_df.loc[c.key,'fold']) for c in chats]); verticals=np.array([c.vertical for c in chats]); gold=np.array([c.target for c in chats],object)
    for c in chats:
        if str(folds_df.loc[c.key,'chat_id'])!=c.chat_id: raise ValueError('fold id mismatch')
    data=read_inputs(chats,'oof'); testdata=read_inputs(test,'test'); prep=prepare(data); testprep=prepare(testdata)
    discovered=discover_completed_models(out,[c.key for c in chats],[c.key for c in test])
    extra,test_extra=read_extra(discovered,chats,test,folds)
    weights=[PRIOR,np.array([1.,0,0,0,0]),np.array([.75,0,.25,0,0]),np.array([.55,.15,.20,.10,0]),np.array([.55,.10,.20,.10,.05]),np.array([.70,.10,.20,0,0]),np.array([.65,0,.20,.15,0]),np.array([.60,0,.20,.10,.10]),np.array([.50,.20,.20,.05,.05]),np.array([.80,0,.15,.05,0]),np.array([.50,.05,.35,.10,0])]
    rows=[]; results={}; policies={}; caches={}
    extra_names=list(extra)
    mode_prep=prepare(data[:3]+[extra[n] for n in extra_names]+data[3:],3+len(extra_names)) if extra_names else prep
    mode_testprep=prepare(testdata[:3]+[test_extra[n] for n in extra_names]+testdata[3:],3+len(extra_names)) if extra_names else testprep
    def expand(w): return np.r_[w[:3],np.zeros(len(extra_names)),w[3:]]
    mode_weights=[expand(w) for w in weights]
    mode_prior=expand(PRIOR)
    if extra_names:
        mode_weights.append(np.r_[.85*PRIOR[:3],np.full(len(extra_names),.15/len(extra_names)),.85*PRIOR[3:]])
        for j in range(len(extra_names)):
            w=.85*mode_prior.copy();w[3+j]=.15;mode_weights.append(w)
    for mode in 'AB':
        cache=[evaluate_weights(mode_prep,w,mode) for w in mode_weights]; caches[mode]=cache
        for per in [False,True]:
            name=f'Mode {mode} '+('per-vertical' if per else 'global'); pred,pol=cross_fit(folds,verticals,gold,cache,mode_weights,per,mode_prior);results[name]=pred;policies[name]=pol;rows.append(report_row(name,gold,pred,verticals))
    # Fixed comparisons use the conventional 0.5 presence cutoff on best span versus NONE.
    for name,w in [('ruroberta_long',weights[1]),('rumodernbert',np.array([0.,1,0,0,0])),('span_reranker',np.array([0.,0,1,0,0])),('blend_span_reranker',weights[2]),('fixed_all',weights[4])]:
        word,top=evaluate_weights(prep,w,'A'); none=(prep[1]@w[:3]+(1-prep[2])@w[3:])/(sum(w[:3])+(1-prep[2])@w[3:]); pred=np.where(top>none,word,'NONE'); rows.append(report_row(name,gold,pred,verticals))
        if name=='fixed_all': results[name]=pred
    # Binary models cannot extract a span; evaluate their presence with ruroberta's top span.
    word,_=evaluate_weights(prep,weights[1],'A')
    for j,name in enumerate(NAMES[3:]): rows.append(report_row(name+' (ruroberta span)',gold,np.where(prep[2][:,j]>=.5,word,'NONE'),verticals))
    for name,pools in extra.items(): rows.append(report_row(name,gold,pool_predictions(pools),verticals))
    balanced=architecture_pools(data,extra);balanced_pred=pool_predictions(balanced)
    rows.append(report_row('architecture_balanced',gold,balanced_pred,verticals));results['architecture_balanced']=balanced_pred
    best=max(results,key=lambda k:next(r['Macro-F1'] for r in rows if r['model']==k)); base=results[best]; base_score=scores(gold,base,verticals); suffix={}; variants={}
    for group in ['A','B','AB']:
        pp=np.array([extend_unit(x,c.messages,group) if x!='NONE' else x for x,c in zip(base,chats)],object); variants[group]=pp; sc=scores(gold,pp,verticals)
        suffix[group]={'helped':int(np.sum((base!=gold)&(pp==gold))),'broken':int(np.sum((base==gold)&(pp!=gold))),'net_change':int(np.sum((base!=gold)&(pp==gold))-np.sum((base==gold)&(pp!=gold))),'delta':{v:sc[v]-base_score[v] for v in ['Macro-F1',*VERTICALS]}}
    eligible=[g for g in suffix if suffix[g]['delta']['Macro-F1']>0 and suffix[g]['delta']['Services']>=0]; group=max(eligible,key=lambda g:suffix[g]['delta']['Macro-F1']) if eligible else ''
    tv=np.array([c.vertical for c in test]); pred=np.empty(len(test),object)
    if best=='architecture_balanced':
        pred=pool_predictions(architecture_pools(testdata,test_extra))
    elif best=='fixed_all':
        w=weights[4]; word,top=evaluate_weights(testprep,w,'A')
        none=(testprep[1]@w[:3]+(1-testprep[2])@w[3:])/(sum(w[:3])+(1-testprep[2])@w[3:])
        pred=np.where(top>none,word,'NONE')
    else:
        for v in VERTICALS:
            w=np.mean([pol['weights'][v] for pol in policies[best]],axis=0)
            tau=np.mean([pol['thresholds'][v] for pol in policies[best]])
            word,top=evaluate_weights(mode_testprep,w,best[5]); mask=tv==v
            pred[mask]=np.where(top[mask]>=tau,word[mask],'NONE')
    pred=[extend_unit(s,c.messages,group) if group and s!='NONE' else s for s,c in zip(pred,test)]
    answer=out/'answer.csv'
    write_submission(answer, test, pred, exact_buyer=True)
    if args.promote_submission:
        import shutil;shutil.copyfile(answer,ROOT/'answer.csv')
    pd.DataFrame(rows).to_csv(report/'experiments.csv',index=False)
    (out/'policies.json').write_text(json.dumps(policies,indent=2),encoding='utf8'); (out/'suffix.json').write_text(json.dumps(suffix,indent=2),encoding='utf8')
    lines=['# Ensemble of exact strings', '', 'Outer-fold tuning excludes held-out labels. The saved Level-1 OOF models themselves trained on other folds, including each outer held-out fold; therefore this is not fully nested cross-fitting and estimates may be optimistic. Model and suffix policy selection also uses the combined OOF results and is exploratory.', '','```csv\n'+pd.DataFrame(rows).to_csv(index=False)+'```','',f'Selected: {best}; suffix: {group or "none"}. Test uses mean fold weights and thresholds for tuned models; fixed models retain their fixed policy.','', 'Suffix results:', '```json',json.dumps(suffix,indent=2),'```', '', f'Completed alternative models models: {list(discovered)}. Mode A/B use the same fixed candidate grid plus 15% alternative models weight candidates; weights in policies.json are ordered {NAMES[:3]+extra_names+NAMES[3:]}.  Architecture-balanced span mass is 0.85 split equally among ruRoBERTa (including reranker), RuModernBERT, and each discovered alternative models backbone; verifier and CPU presence retain 0.10 and 0.05 NONE-only weights.', '', 'Binary models use the ruroberta top span, since presence alone cannot extract text. Threshold is on the best final span probability; fixed baselines use argmax including NONE. Predictions are normalized over saved candidates and NONE.']
    (report/'summary.md').write_text('\n'.join(lines),encoding='utf8');print('\n'.join(lines))
if __name__=='__main__': main()
