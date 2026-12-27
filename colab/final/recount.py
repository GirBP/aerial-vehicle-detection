"""Reproduce the tables from saved boxes. No model and no GPU required."""
import sys, json, math, hashlib, zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from avd.common import load_json as get,EVAL_CLIPS,sha256
import evaluate as ev, evaluate_ttfd as tm
def same(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-8)
    return a==b
def recount(folder):
    d=get(folder/'decision.json')
    key=sha256(folder/'decision.json')
    assert sha256(root/d['weights'])==d['weights_sha256']
    ft={};dt={}
    for c in EVAL_CLIPS:
        p,q=[get(folder/m/(c+'.json')) for m in ['predictions','predictions_dense']]
        assert p['decision_sha256']==q['decision_sha256']==key and p['inference']==q['inference']==d['inference']
        ft[c]=ev.frames_of(c,p['frames'])
        dt[c]=tm.measure_clip(c,q['frames'],d['conf'])
    scores=ev.measure(ft,d['conf'])
    dt['all']=tm.pooled(dt)
    for file,v in [('metrics',scores),('ttfd',dt)]:
        saved=get(folder/(file+'.json'))
        if not (saved['decision_sha256']==key and saved['conf']==d['conf'] and same(v,saved['clips'])):
            raise ValueError(folder.name+' '+file+' mismatch')
    print('OK',folder.name,scores['all']['ap50_both_bands'])
if __name__=='__main__':
    for k,v in get(root/'_receipt.json')['sha256'].items():
        if sha256(root/k)!=v:raise ValueError('Hash mismatch '+k)
    for f in [root/'results/final',*sorted((root/'results/comparisons').glob('*'))]:recount(f)
