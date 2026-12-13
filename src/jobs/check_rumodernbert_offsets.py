"""Audit raw and whitespace-adjusted token offsets for all labeled targets."""
import sys
from pathlib import Path
if __package__ in (None, ''): sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import re
from collections import Counter
from src.data import load_split, NONE

MODEL = 'deepvk/RuModernBERT-base'
REVISION = '8aee6f818db9070b635a549580dc64dcfa03e39a'

def clean_span(s):
    return re.sub(r'[?\s]+$', '', s).lstrip()

def token_span(offsets, start, end):
    return next(((i,j) for i,(a,b) in enumerate(offsets) if a == start and b > a for j,(c,d) in enumerate(offsets) if d == end and d > c and i <= j), None)

def classify(text, target, offsets, intervals=None):
    positions = [m.start() for m in re.finditer(re.escape(target), text)] if target else []
    if intervals is not None: positions = [p for p in positions if any(a <= p and p + len(target) <= b for a,b in intervals)]
    if not positions: return 'absent'
    if any(token_span(offsets, p, p + len(target)) for p in positions): return 'exact'
    for p in positions:
        end = p + len(target)
        for a,b in offsets:
            if not (a <= p < b): continue
            for c,d in offsets:
                if c < end <= d and a <= c and not text[a:p].strip() and not text[end:d].strip() and clean_span(text[a:d]) == clean_span(target):
                    return 'whitespace'
    for p in positions:
        end=p+len(target)
        if any(a < p < b and text[a:p].strip() or a < end < b and text[end:b].strip() for a,b in offsets if b>a): return 'collision'
    raise ValueError(f'Unclassified token alignment: {target!r} in {text!r}')

def main():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,trim_offsets=False,use_fast=True)
    if not tok.is_fast: raise RuntimeError('fast tokenizer required')
    chats=load_split(Path('data'),'train')+load_split(Path('data'),'val')
    counts=Counter(); records=[]
    priority={'exact':0,'whitespace':1,'collision':2,'absent':3}
    for chat in chats:
        if chat.target==NONE: continue
        from src.data import render
        text,_=render(chat)
        intervals=[]; cursor=len(f"Категория: {chat.vertical}\n")
        for message in chat.messages:
            marker='[SELLER] ' if message.seller else '[BUYER] '
            start=cursor+len(marker); end=start+len(message.text)
            intervals.append((start,end)); cursor=end+1
        offsets=tok(text,return_offsets_mapping=True,truncation=False,verbose=False)['offset_mapping']
        bucket=classify(text,chat.target,offsets,intervals)
        counts[bucket]+=1
        if bucket != 'exact': records.append({'key':chat.key,'chat_id':chat.chat_id,'target':chat.target,'bucket':bucket})
    out=Path('artifacts/price_refinement/reports'); out.mkdir(parents=True,exist_ok=True)
    result={'positive':sum(counts.values()), **{k:counts[k] for k in ('exact','whitespace','collision','absent')},'revision':REVISION}
    (out/'rumodernbert_offsets.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    details = Path("artifacts/audits")
    details.mkdir(parents=True, exist_ok=True)
    (details/'rumodernbert_offset_details.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__': main()
