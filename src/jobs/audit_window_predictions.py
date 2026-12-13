"""Read-only audit of saved nested stacking predictions; no model or submission artifacts are modified."""
import sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
from src.data import load_split, VERTICALS, NONE, render
from src.contracts import read_stage_rows
from src.metrics import counts, error_type
from src.postprocess import best_price, choose, optimal_threshold

ROOT = Path('artifacts/ruroberta_long')
OUT = Path('artifacts/window_audit')
MODELS = {'ruroberta_long': ROOT, **{n: ROOT/n for n in ('l2_lgbm','l2_catboost','l2_tabm','clean_blend')}}

def oracle(gold, candidates, k):
    eligible = [(g, c) for g,c in zip(gold,candidates,strict=True) if g != NONE]
    return sum(g in c[:k] for g,c in eligible)/len(eligible) if eligible else 0.

def shrink(tau, anchor, weight):
    return (1-weight)*tau + weight*anchor

def main():
    import argparse

    argparse.ArgumentParser(description="Audit saved OOF predictions for the windowed encoder and its stacks.").parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    chats = load_split(Path('data'),'train')+load_split(Path('data'),'val')
    folds = pd.read_parquet('artifacts/folds.parquet')
    if list(folds.key) != [c.key for c in chats] or list(folds.chat_id.astype(str)) != [c.chat_id for c in chats]:
        raise ValueError('fold identity mismatch')
    fs = folds.fold.to_numpy()
    pools = {n:read_stage_rows(p/'oof.jsonl', chats, fs.tolist()) for n,p in MODELS.items()}
    metrics = {n:json.loads((p/'metrics.json').read_text()) for n,p in MODELS.items()}
    preds = {n:[choose(c,p,metrics[n]['nested_thresholds'][str(int(f))]) for c,p,f in zip(chats,ps,fs,strict=True)] for n,ps in pools.items()}
    rows=[]
    for n, pred in preds.items():
        for v in VERTICALS:
            idx=[i for i,c in enumerate(chats) if c.vertical==v]
            cs=counts([chats[i].target for i in idx],[pred[i] for i in idx])
            errors={e:0 for e in ('false_positive','false_negative','boundary','lower_price','wrong_span')}
            for i in idx:
                e=error_type(chats[i].target,pred[i],chats[i].buyers)
                if e in errors: errors[e]+=1
            rows.append(dict(model=n,vertical=v,P=cs.predicted,T=cs.true,C=cs.correct,precision=cs.correct/cs.predicted if cs.predicted else 0,recall=cs.correct/cs.true if cs.true else 0,F1=cs.f1,**errors))
    pd.DataFrame(rows).to_csv(OUT/'counts_errors.csv',index=False)
    sources={'ruroberta_long':pools['ruroberta_long']}
    for name in ('xlm_roberta','rubert'):
        path=Path('artifacts')/name/'oof.jsonl'
        if path.exists(): sources[name]=read_stage_rows(path,chats,fs.tolist())
    from src.amounts import offers
    sources['baseline'] = [{s.text: 0.0 for turn in c.buyers for s in offers(turn, expanded=True)} for c in chats]
    # Union is ranked by the maximum per-model candidate probability, with deterministic ties.
    rankings={}
    for label, names in [('ruroberta_long',['ruroberta_long']),('union_max_probability',list(sources))]:
        rankings[label]=[]
        for i in range(len(chats)):
            merged={}
            for n in names:
                for s,p in sources[n][i].items():
                    if s!=NONE: merged[s]=max(merged.get(s,0),p)
            rankings[label].append(sorted(merged,key=lambda s:(-merged[s],s)))
    records=[]
    for v in VERTICALS:
        idx=[i for i,c in enumerate(chats) if c.vertical==v]
        for label, lists in rankings.items():
            records.append(dict(vertical=v,source=label,**{f'top_{k}':oracle([chats[i].target for i in idx],[lists[i] for i in idx],k) for k in (1,3,5,10)}))
    pd.DataFrame(records).to_csv(OUT/'oracle_recall.csv',index=False)
    # F1/2 is estimated solely from inner predictions trained without the outer fold.
    anchors = {}
    for f in range(5):
        inner_chats=[]; inner_pools=[]
        for other in range(5):
            if other==f: continue
            a,b=sorted((f,other))
            both=[i for i,x in enumerate(fs) if x in (a,b)]
            ps=read_stage_rows(ROOT/f'inner_{a}_{b}'/'held.jsonl',[chats[i] for i in both],[int(fs[i]) for i in both])
            for i,p in zip(both,ps,strict=True):
                if fs[i]==other:
                    inner_chats.append(chats[i]); inner_pools.append(p)
        anchors[f]={}
        for v in VERTICALS:
            pairs=[(c,best_price(p)) for c,p in zip(inner_chats,inner_pools,strict=True) if c.vertical==v]
            _,f1=optimal_threshold(np.array([x[1][1] for x in pairs]),np.array([c.target==s and s!=NONE for c,(s,_) in pairs]),sum(c.target!=NONE for c,_ in pairs))
            anchors[f][v]=f1/2
    shrink_rows=[]
    for w in (0.,.25,.5,.75,1.):
        pp=[NONE]*len(chats); cuts={v:[] for v in VERTICALS}
        for f in range(5):
            for v in VERTICALS:
                tau=metrics['ruroberta_long']['nested_thresholds'][str(f)][v]
                cut=shrink(tau,anchors[f][v],w); cuts[v].append(cut)
                for i in np.flatnonzero((fs==f) & np.array([c.vertical==v for c in chats])):
                    pp[i]=choose(chats[i],pools['ruroberta_long'][i],{v:cut})
        result={'weight':w,'anchor':'inner_f1_over_2'}
        for v in VERTICALS:
            idx=[i for i,c in enumerate(chats) if c.vertical==v]
            result[v]=counts([chats[i].target for i in idx],[pp[i] for i in idx]).f1
            result[v+'_threshold_std']=float(np.std(cuts[v]))
        result['macro_f1']=sum(result[v] for v in VERTICALS)/4
        shrink_rows.append(result)
    pd.DataFrame(shrink_rows).to_csv(OUT/'threshold_shrinkage.csv',index=False)
    errors=[]
    for i,c in enumerate(chats):
        if c.vertical not in ('Services','Realty'): continue
        ps=[preds[n][i] for n in MODELS]
        if c.target in ps and len(set(ps))==1: continue
        text,_=render(c); low=text.lower(); tags=[]
        # Word count is a proxy, not a tokenizer measurement.
        if len(text.split())>512: tags.append('>512_words_proxy')
        for tag,pattern in [('avito_questionnaire',r'анкета|опросник'),('has_voice',r'голосов|аудио'),('role_inversion',r'я продавец|я покупатель'),('seller_refusal',r'не прода|не отдам|не уступ')]:
            if re.search(pattern,low): tags.append(tag)
        if any(error_type(c.target,p,c.buyers)=='boundary' for p in ps): tags.append('boundary_mismatch')
        confidence=max(best_price(pools[n][i])[1] for n in MODELS)
        errors.append((confidence,i,tags))
    lines=['# Services and Realty errors and disagreements','', 'Ranked by highest candidate probability. Length is a word-count proxy; tags are heuristic.','']
    for conf,i,tags in sorted(errors,reverse=True)[:100]:
        c=chats[i]; parts=[]
        for n in MODELS:
            span,prob=best_price(pools[n][i]); parts.append(f'{n}: {preds[n][i]!r} (top candidate {prob:.3f})')
        lines.append(f'- `{c.chat_id}` {c.vertical}, gold {c.target!r}; '+ '; '.join(parts)+f'; words {len(render(c)[0].split())}; tags {", ".join(tags) or "–"}')
    (OUT/'services_realty_errors.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Wrote diagnostics for {len(chats)} dialogues to {OUT}')
if __name__=='__main__': main()
