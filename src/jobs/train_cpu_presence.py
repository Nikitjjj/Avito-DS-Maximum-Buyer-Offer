"""Five outer-fold TF-IDF presence model and fixed, cross-fitted blend."""
import sys
from pathlib import Path
if __package__ in (None, ''): sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from src.data import load_split, render, NONE
from src.metrics import scores
from src.contracts import read_stage_rows, write_stage_rows
from src.postprocess import best_price

OUT=Path('artifacts/price_refinement/cpu_presence')
def blend_score(pool, p_has_price, weight=.25):
    _,p=best_price(pool)
    base_has=1-pool[NONE]
    return p*((1-weight)+weight*p_has_price/max(base_has,1e-12))

def calibration_split(chats, train_indices, fold):
    fit, cal = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42+fold).split(train_indices, groups=[chats[i].fingerprint for i in train_indices]))
    return train_indices[fit], train_indices[cal]

def write_compatible(chats, test, folds, oof, test_prob):
    def pool_with_presence(pool, probability):
        candidates={k:v for k,v in pool.items() if k!=NONE}; total=sum(candidates.values())
        if not total: return {NONE:1.}
        return {NONE:1-float(probability), **{k:float(probability)*v/total for k,v in candidates.items()}}
    for name, rows, fs, probabilities in [('oof',chats,list(folds),oof),('test',test,[-1]*len(test),test_prob)]:
        source=read_stage_rows(Path('artifacts/ruroberta_long')/(name+'.jsonl'),rows,fs)
        write_stage_rows(OUT/(name+'.jsonl'),rows,[pool_with_presence(p,q) for p,q in zip(source,probabilities,strict=True)],fs)
    (OUT/'contract.json').write_text(json.dumps({'candidate_source':'artifacts/ruroberta_long','presence_source':'cpu_presence','note':'Candidate distributions reuse ruRoberta span proposals; binary outputs are in parquet.'},indent=2)+'\n')

def main():
    import argparse

    argparse.ArgumentParser(description='Train the CPU price presence classifier.').parse_args()
    chats=load_split(Path('data'),'train')+load_split(Path('data'),'val'); test=load_split(Path('data'),'test')
    f=pd.read_parquet('artifacts/folds.parquet')
    assert list(f.key)==[c.key for c in chats] and list(f.chat_id)==[c.chat_id for c in chats] and set(f.fold)==set(range(5))
    folds=f.fold.to_numpy(); labels=np.array([c.target!=NONE for c in chats]); texts=[render(c)[0] for c in chats]; tt=[render(c)[0] for c in test]
    oof=np.zeros(len(chats)); preds=[]
    for fold in range(5):
        tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
        fit,cal=calibration_split(chats,tr,fold)
        matrices=[]
        for analyzer,ngram,features in [('word',(1,2),200000),('char',(2,5),300000)]:
            vec=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=2,max_features=features,sublinear_tf=True,dtype=np.float32)
            x=vec.fit_transform([texts[i] for i in fit]); matrices.append((x,vec.transform([texts[i] for i in cal]),vec.transform([texts[i] for i in va]),vec.transform(tt)))
        model=LogisticRegression(C=4,max_iter=500,solver='liblinear',random_state=42)
        model.fit(hstack([m[0] for m in matrices],format='csr'),labels[fit])
        calibrator=LogisticRegression(C=1e6,solver='lbfgs',max_iter=500)
        calibrator.fit(model.decision_function(hstack([m[1] for m in matrices],format='csr')).reshape(-1,1),labels[cal])
        oof[va]=calibrator.predict_proba(model.decision_function(hstack([m[2] for m in matrices],format='csr')).reshape(-1,1))[:,1]
        preds.append(calibrator.predict_proba(model.decision_function(hstack([m[3] for m in matrices],format='csr')).reshape(-1,1))[:,1])
        print(f'fold {fold} completed',flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'key':[c.key for c in chats],'chat_id':[c.chat_id for c in chats],'fold':folds,'p_has_price':oof}).to_parquet(OUT/'oof.parquet',index=False)
    pd.DataFrame({'key':[c.key for c in test],'chat_id':[c.chat_id for c in test],'fold':-1,'p_has_price':np.mean(preds,axis=0)}).to_parquet(OUT/'test.parquet',index=False)
    write_compatible(chats,test,folds.tolist(),oof,np.mean(preds,axis=0))
    pools=read_stage_rows(Path('artifacts/ruroberta_long/oof.jsonl'),chats,folds.tolist())
    thresholds=json.loads(Path('artifacts/ruroberta_long/metrics.json').read_text())['nested_thresholds']
    base=[]; blended=[]
    for c,p,fld,prob in zip(chats,pools,folds,oof,strict=True):
        span,score=best_price(p); cut=thresholds[str(fld)][c.vertical]
        base.append(span if score>cut else NONE); blended.append(span if blend_score(p,prob)>cut else NONE)
    gold=[c.target for c in chats]; verticals=[c.vertical for c in chats]; before=scores(gold,base,verticals); after=scores(gold,blended,verticals)
    result={'auc':roc_auc_score(labels,oof),'f1_at_0.5':f1_score(labels,oof>=.5),'brier':brier_score_loss(labels,oof),'blend_weight_fixed':.25,'baseline':before,'blend':after,'delta':{k:after[k]-before[k] for k in before},'calibration':'sigmoid fitted on a group-disjoint subset of each outer training fold','note':'Prespecified blend weight and saved baseline thresholds; no held-out labels used in blend fitting.'}
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
