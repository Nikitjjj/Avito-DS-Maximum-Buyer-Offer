"""Sequential GPU experiments with durable manifests and independent failure handling."""
import argparse
import fcntl
import json
import sys
import traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
from src.contracts import atomic_json, digest
from src.jobs.run_holdout_comparison import run_worker
from src.jobs.llm_ensemble.common import OUT, LOGS, signature


def stages():
    py=sys.executable
    llm=[py,'-u','src/jobs/llm_ensemble/llm.py']
    stack=[py,'-u','src/jobs/llm_ensemble/stack.py']
    bge=[py,'-u','src/jobs/llm_ensemble/bge.py']
    both=lambda name:[f'{name}/val_generated.jsonl',f'{name}/test_generated.jsonl',f'{name}/adapter/adapter_model.safetensors']
    score=lambda name:[f'{name}/val_scores.jsonl',f'{name}/test_scores.jsonl']
    return {
        'bge_check':(bge+['--smoke'],[],['bge/smoke.json']),
        'qwen_check':(llm+['--model','qwen','--smoke'],[],['qwen/smoke.json']),
        'tlite_check':(llm+['--model','tlite','--smoke'],[],['tlite/smoke.json']),
        'bge':(bge,['bge_check'],['bge/model.pt','bge/held.jsonl','bge/test.jsonl','bge/val_raw.jsonl','bge/test_raw.jsonl','bge/metrics.json','bge/answer.csv']),
        'qwen':(llm+['--model','qwen'],['qwen_check'],both('qwen')),
        'qscore':(llm+['--model','qwen','--mode','score'],['qwen'],score('qwen')),
        'stack_qwen':(stack+['--models','qwen'],['qwen','qscore'],['stack_qwen/answer.csv','stack_qwen/metrics.json','stack_qwen/base.joblib','stack_qwen/enhanced.joblib']),
        'tlite':(llm+['--model','tlite'],['tlite_check'],both('tlite')),
        'stack_tlite':(stack+['--models','tlite'],['tlite'],['stack_tlite/answer.csv','stack_tlite/metrics.json','stack_tlite/base.joblib','stack_tlite/enhanced.joblib']),
        'qscore_full':(llm+['--model','qwen','--mode','score'],['qwen','tlite'],score('qwen')),
        'stack_full':(stack+['--models','qwen,tlite'],['qwen','tlite','qscore_full'],['stack_qwen_tlite/answer.csv','stack_qwen_tlite/metrics.json','stack_qwen_tlite/base.joblib','stack_qwen_tlite/enhanced.joblib']),
        'tlite_score':(llm+['--model','tlite','--mode','score'],['tlite'],score('tlite')),
    }


def valid_marker(name,commands):
    path=OUT/f'{name}_complete.json'
    try:
        info=json.loads(path.read_text());cmd,deps,outputs=commands[name]
        return info['signature']==signature(cmd[2:]) and all(
            (OUT/f).exists() and digest(OUT/f)==h for f,h in info['outputs'].items()) and set(info['outputs'])==set(outputs)
    except (OSError,ValueError,KeyError):return False


def run_queue(names,resume,commands):
    statuses={}
    for name in names:
        cmd,deps,outputs=commands[name]
        blocked=[d for d in deps if statuses.get(d) not in ('ok','reused') and
                 (d in statuses or not valid_marker(d,commands))]
        if blocked:
            statuses[name]='skipped';print(f'{name}: unavailable dependencies {blocked}',flush=True)
            atomic_json(OUT/'status.json',statuses);continue
        # Stacks/scores are cheap to restart from their own prediction caches and
        # depend on optional models; never skip them solely by a command hash.
        reusable=name in ('bge_check','qwen_check','tlite_check','bge','qwen','tlite')
        if resume and reusable and valid_marker(name,commands):
            statuses[name]='reused';atomic_json(OUT/'status.json',statuses);continue
        marker=OUT/f'{name}_complete.json';marker.unlink(missing_ok=True)
        print(f'{name}: starting; log {LOGS/name}.log',flush=True)
        try:
            status=run_worker(cmd,LOGS/f'{name}.log')
            if status=='ok':
                missing=[f for f in outputs if not (OUT/f).exists()]
                if missing:raise ValueError(f'Missing outputs: {missing}')
                atomic_json(marker,{'signature':signature(cmd[2:]),'outputs':{f:digest(OUT/f) for f in outputs}})
            statuses[name]=status
        except Exception:
            traceback.print_exc();statuses[name]='failed'
        atomic_json(OUT/'status.json',statuses)
        print(f'{name}: {statuses[name]}; independent stages continue',flush=True)
        try:
            select_finalist(statuses)
        except Exception:
            traceback.print_exc();statuses[name]='failed'
            atomic_json(OUT/'status.json',statuses)
    return statuses


def select_finalist(statuses):
    import csv
    from src.data import NONE, load_split
    finalists={}
    mapping={'stack_qwen':'stack_qwen','stack_tlite':'stack_tlite','stack_full':'stack_qwen_tlite'}
    for stage,folder in mapping.items():
        if statuses.get(stage) not in ('ok','reused'):continue
        metrics=json.loads((OUT/folder/'metrics.json').read_text())
        for variant,result in metrics.items():
            finalists[f'{folder}/{variant}']={'score':result['scores']['Macro-F1'],'file':f'{folder}/answer_{variant}.csv'}
    if statuses.get('bge') in ('ok','reused'):
        metrics=json.loads((OUT/'bge/metrics.json').read_text())
        finalists['bge']={'score':metrics['crossfit_selection']['Macro-F1'],'file':'bge/answer.csv'}
    if not finalists:return
    best=max(finalists,key=lambda n:finalists[n]['score']);path=OUT/finalists[best]['file']
    chats=load_split(ROOT/'data','test')
    with path.open() as stream:
        reader=csv.DictReader(stream)
        if reader.fieldnames!=['chat_id','target_price']:raise ValueError('Invalid submission columns')
        rows=list(reader)
    byid={r['chat_id']:r['target_price'] for r in rows}
    if len(rows)!=len(chats) or set(byid)!={c.chat_id for c in chats}:raise ValueError('Invalid submission IDs')
    for c in chats:
        answer=byid[c.chat_id]
        if not answer or (answer!=NONE and not any(answer in t for t in c.buyers)):raise ValueError('Ungrounded submission')
    temp=OUT/'answer.tmp';temp.write_bytes(path.read_bytes());temp.replace(OUT/'answer.csv')
    atomic_json(OUT/'finalists.json',{'selected':best,'results':finalists,'note':'Exploratory selection on val; hidden-test score unknown.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('--stages');p.add_argument('--resume',action='store_true')
    p.add_argument('--checks-only',action='store_true');p.add_argument('--extended',action='store_true')
    p.add_argument('--smoke',choices=['bge','qwen','tlite']);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);LOGS.mkdir(parents=True,exist_ok=True)
    commands=stages();names=list(commands)[:-1]
    if a.extended:names+=['tlite_score','stack_full']
    if a.stages:names=a.stages.split(',')
    if a.checks_only:names=['bge_check','qwen_check','tlite_check']
    if a.smoke:names=[a.smoke+'_check']
    if any(n not in commands for n in names):p.error('Unknown stage')
    with (OUT/'run.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another LLM ensemble run is active')
        statuses=run_queue(names,a.resume,commands)
    if any(s in ('failed','skipped') for s in statuses.values()):raise SystemExit(1)


if __name__=='__main__':main()
