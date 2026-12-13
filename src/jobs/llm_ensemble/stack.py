"""Candidate stacking with grouped outer validation and inner threshold tuning."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.amounts import amount_value
from src.baselines.tfidf import TfidfRanker
from src.contracts import atomic_json, read_stage_rows
from src.data import NONE, VERTICALS, load_split, text_folds
from src.holdout_experiment import load_holdout
from src.metrics import scores
from src.postprocess import choose, thresholds

from src.jobs.llm_ensemble.common import OUT, read_rows
from src.jobs.llm_ensemble.llm import candidates


def load_features(split, models, enhanced, sparse, *, source=None, data_dir=None):
    source = OUT if source is None else source
    data_dir = ROOT / "data" if data_dir is None else data_dir
    chats=load_split(data_dir, split)
    path=source/'bge'/('held.jsonl' if split=='val' else 'test.jsonl')
    pools=read_stage_rows(path,chats,[0 if split=='val' else -1]*len(chats)) if path.exists() and (source/'bge/fit.json').exists() else [{NONE:1.} for _ in chats]
    raw=read_rows(source/'bge'/f'{split}_raw.jsonl') if (source/'bge/fit.json').exists() else {}
    generations=[read_rows(source/name/f'{split}_generated.jsonl') for name in models]
    score_names=[name for name in models if name=='qwen' or (enhanced and (source/name/f'{split}_scores.jsonl').exists())]
    sources=[read_rows(source/name/f'{split}_scores.jsonl') for name in score_names]
    for source in generations+sources:
        if set(source)!={c.key for c in chats}:raise ValueError('Incomplete predictions')
    X,y,owners,spans=[],[],[],[]
    for i,(chat,pool) in enumerate(zip(chats,pools)):
        gens=[g[chat.key]['generated'] for g in generations]
        available=set(candidates(chat,pool)) | {g['span'] for g in gens}
        for source in sources:available.update(source[chat.key]['scores'])
        available=sorted(available-{NONE})
        values=[amount_value(s,expanded=True) for s in available]
        numeric=[v for v in values if v is not None]
        buyer='\n'.join(chat.buyers);seller='\n'.join(m.text for m in chat.messages if m.seller)
        b=raw.get(chat.key,{'span':NONE,'margin':-100.,'prob':0.})
        for span,value in zip(available,values):
            if not any(span in t for t in chat.buyers):raise ValueError('Candidate outside buyer text')
            row=[b['prob']*(span==b['span']), b['margin']*(span==b['span']), float(span==b['span']),
                 float(b['span']!=NONE and span!=b['span'] and (span in b['span'] or b['span'] in span))]
            for g in gens:
                row += [g['prob']*(span==g['span']),float(span==g['span']),float(g['span']==NONE),
                        g['prob']*(g['span']==NONE),g['p_none_first'],
                        float(g['span']!=NONE and span!=g['span'] and (span in g['span'] or g['span'] in span))]
            row += [float(span==b['span'])+sum(span==g['span'] for g in gens)]
            for source in sources:
                ss=source[chat.key]['scores']; lp=ss.get(span,{'sum':-100.,'mean':-100.})
                all_lp=np.array([v['sum'] for v in ss.values()]);lse=np.logaddexp.reduce(all_lp)
                row += [lp['sum'],lp['sum']-ss[NONE]['sum'],float(np.exp(lp['sum']-lse)),
                        float(sum(all_lp>lp['sum'])),ss[NONE]['sum']-lse,float(span not in ss)]
            positions=[j for j,m in enumerate(chat.messages) if not m.seller and span in m.text]
            row += [float(value is not None and numeric and value>=max(numeric)),
                    float(value is not None and len(numeric)>1 and value<=min(numeric)),len(available),
                    float(span in seller),buyer.count(span),(len(chat.messages)-1-max(positions))/max(1,len(chat.messages)),
                    len(span),float(any(c.isalpha() for c in span)),float(' ' in span)]
            row += [float(chat.vertical==v) for v in VERTICALS]
            if enhanced:
                row += [sparse[i].get(span,0),np.log1p(max(0,value or 0)),buyer.rfind(span)/max(1,len(buyer))]
            X.append(row);y.append(span==chat.target);owners.append(i);spans.append(span)
    return chats,np.asarray(X,dtype=float),np.asarray(y,dtype=int),np.asarray(owners),spans


def fit_models(X,y):
    lr=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=500,random_state=42))
    gb=HistGradientBoostingClassifier(max_iter=300,learning_rate=.05,max_leaf_nodes=15,
                                     min_samples_leaf=30,l2_regularization=1,random_state=42)
    return [m.fit(X,y) for m in (lr,gb)]


def predict_models(models,X):
    return sum(m.predict_proba(X)[:,1] for m in models)/len(models)


def fit_predict(X, y, train_rows, predict_rows):
    if len(np.unique(y[train_rows])) < 2:
        return np.full(len(predict_rows), float(y[train_rows].mean()) if len(train_rows) else 0.)
    return predict_models(fit_models(X[train_rows],y[train_rows]),X[predict_rows])


def to_pools(indices, owners, spans, probabilities):
    pools = {i: {NONE:0.} for i in indices}
    for owner, span, probability in zip(owners, spans, probabilities):
        if owner in pools:
            pools[owner][span] = float(probability)
    return [pools[i] for i in indices]


def decision_thresholds(chats,pools,policy):
    fixed=[choose(c,p,dict.fromkeys(VERTICALS,.5)) for c,p in zip(chats,pools)]
    f1=scores([c.target for c in chats],fixed,[c.vertical for c in chats])
    anchor={v:f1[v]/2 for v in VERTICALS}
    if policy=='anchor':return anchor
    learned=thresholds(chats,pools)
    return {v:.5*learned[v]+.5*anchor[v] for v in VERTICALS}


def evaluate_variant(data, policy="anchor", *, seed=42, details=False):
    chats, X, y, owners, spans = data
    spans = np.asarray(spans)
    predictions = [NONE]*len(chats)
    oof = np.zeros(len(X))
    for train_ids, held_ids in text_folds(chats, seed, 5):
        train_chats = [chats[i] for i in train_ids]
        inner_probs = np.zeros(len(X))
        for it, iv in text_folds(train_chats, 17, 3):
            fit_ids = [train_ids[i] for i in it]; cal_ids = [train_ids[i] for i in iv]
            ti = np.flatnonzero(np.isin(owners, fit_ids)); vi = np.flatnonzero(np.isin(owners, cal_ids))
            inner_probs[vi] = fit_predict(X, y, ti, vi)
        cutoffs = decision_thresholds(train_chats, to_pools(train_ids, owners, spans, inner_probs),policy)
        ti = np.flatnonzero(np.isin(owners, train_ids)); vi = np.flatnonzero(np.isin(owners, held_ids))
        oof[vi] = fit_predict(X, y, ti, vi)
        held_pools = to_pools(held_ids, owners, spans, oof)
        for i, pool in zip(held_ids, held_pools):
            predictions[i] = choose(chats[i], pool, cutoffs)
    metric = scores([c.target for c in chats], predictions, [c.vertical for c in chats])
    final_cutoffs = decision_thresholds(chats, to_pools(list(range(len(chats))), owners, spans, oof),policy)
    if details:
        return metric, final_cutoffs, predictions, oof
    return metric, final_cutoffs


def main():
    p = argparse.ArgumentParser(); p.add_argument('--models', default='qwen,tlite'); a=p.parse_args()
    models = a.models.split(',')
    train, val = load_holdout(ROOT/'data'); test=load_split(ROOT/'data','test')
    cache=OUT/'lexical.joblib'
    if cache.exists():
        lexical=joblib.load(cache)
    else:
        lexical=TfidfRanker().fit(train); joblib.dump(lexical,cache)
    sparse_val, sparse_test = lexical.predict(val), lexical.predict(test)
    results = {}
    stage_dir=OUT/('stack_'+'_'.join(models));stage_dir.mkdir(parents=True,exist_ok=True)
    for name, enhanced in [('base',False), ('enhanced',True)]:
        data=load_features('val',models,enhanced,sparse_val)
        metric, cutoffs=evaluate_variant(data,'shrink' if enhanced else 'anchor')
        results[name]={'scores':metric,'thresholds':cutoffs}
        chats, X, y, owners, spans=data
        tc, tx, _, to, ts=load_features('test',models,enhanced,sparse_test)
        fitted=fit_models(X,y)
        joblib.dump({'models':fitted,'thresholds':cutoffs,'sources':models,'enhanced':enhanced},stage_dir/f'{name}.joblib')
        probabilities=predict_models(fitted,tx)
        pools=to_pools(list(range(len(tc))),to,ts,probabilities)
        with (stage_dir/f'answer_{name}.csv').open('w',newline='',encoding='utf8') as stream:
            writer=csv.writer(stream);writer.writerow(['chat_id','target_price'])
            for chat,pool in zip(tc,pools):
                prediction=choose(chat,pool,cutoffs)
                assert prediction==NONE or any(prediction in s for s in chat.buyers)
                writer.writerow([chat.chat_id,prediction])
        atomic_json(stage_dir/'metrics.json',results)
        print(name,metric,flush=True)
    best=max(results,key=lambda n:results[n]['scores']['Macro-F1'])
    (stage_dir/'answer.csv').write_bytes((stage_dir/f'answer_{best}.csv').read_bytes())
    atomic_json(stage_dir/'selection.json',{'selected':best,'note':'Exploratory selection between two architectures on val; not an independent test estimate.'})


if __name__=='__main__':
    main()
