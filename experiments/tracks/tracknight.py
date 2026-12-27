"""Offline YOLO26x + BoT-SORT. A/D development only. Reference tracks are provisional."""
from pathlib import Path
import os,sys,hashlib,json,zipfile,subprocess,time,shutil,traceback,math
from importlib.metadata import version
from types import SimpleNamespace
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'src'))
import cv2,numpy as np,torch
from ultralytics import YOLO
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from avd.common import load_json,sha256,FRAMES,VIDEOS,LABELS
from avd.distance import view_of,bands_of
from avd.tracks import video_frames,dense_indices,without_doubles,give_ids,coverage,confirmed

cfg=YAML.load(check_yaml("botsort.yaml"))
HASH='9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92'
OUT=here/'results'
OUT.mkdir(exist_ok=True)
def save(n,d):
    p=OUT/n
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(d,allow_nan=False,separators=(',',':')))
    tmp.replace(p)
def data(c):
    doc=load_json(here/(c+'.json'))
    meta=load_json(FRAMES/c/'meta.json')
    v=VIDEOS/(c+'.mp4')
    assert doc['video']==sha256(v)
    return v,meta,doc
def predict(c,m):
    v,meta,doc=data(c)
    cache=OUT/(c+'.npz')
    if cache.exists():
        with np.load(cache) as saved:
            assert len(saved.files)==doc['count']
            return [saved[str(i)] for i in range(doc['count'])]
    boxes=[]
    t0=time.monotonic()
    for i,img in video_frames(v):
        r=m.predict(img,classes=[2,5,7],conf=.1,imgsz=1920,max_det=1000,device='0',verbose=False,half=False)[0]
        b=r.boxes.cpu().numpy().data
        assert b.shape[1]==6 and np.isfinite(b).all()
        boxes.append(b)
        if i%200==0:print('DETECT',c,i+1,doc['count'],round(time.monotonic()-t0),flush=True)
    assert len(boxes)==doc['count']
    tmp=cache.with_suffix('.part.npz')
    np.savez_compressed(tmp,**{str(i):b for i,b in enumerate(boxes)})
    tmp.replace(cache)
    return boxes

def setup(step,fuse,doc):
    params=dict(cfg,fuse_score=fuse)
    ids=dense_indices(list(doc['rev'].values()),doc['count'],step)
    return dict(step=step,idx=ids,want=set(ids),cfg=params,tr=BOTSORT(args=SimpleNamespace(**params)),rows={},dups=0,n=0)
def update(q,i,img,arr,dropped):
    b=Boxes(arr.copy(),img.shape[:2])
    tracks=q['tr'].update(b,img,feats=None)
    rows=[]
    for x in tracks:
        # tracker returns xyxy, id, score, class, source index
        assert len(x)==8 and np.isfinite(x).all()
        x1,y1,x2,y2,tid,p,k,_=x.tolist()
        w,h=img.shape[1],img.shape[0]
        box=[round(min(max(z,0.),float(limit)),2) for z,limit in zip([x1,y1,x2,y2],[w,h,w,h])]
        if box[2]>box[0] and box[3]>box[1]:
            rows.append(box+[round(p,4),int(k),int(tid)])
    assert len({r[6] for r in rows})==len(rows)
    q['rows'][i]=rows
    q['dups']+=dropped
    q['n']+=len(arr)-len(rows)
def replay(c,cache):
    v,meta,doc=data(c)
    dev=c in ('A','D')
    modes=[(s,f) for s in (3,2,1) for f in (True,False)] if dev else [(1,True)]
    settings=[setup(s,f,doc) for s,f in modes]
    for i,img in video_frames(v):
        b=cache[i]
        keep=without_doubles(b[:,:4],b[:,4])
        for q in settings:
            if i in q['want']:update(q,i,img,b[keep],len(b)-len(keep))
        if i%250==0:print('REPLAY',c,i+1,len(cache),flush=True)
    summaries=[]
    for q in settings:
        assert list(q['rows'])==q['idx']
        step=q['step']
        native=meta['native_fps']
        settings_used=dict(video_sha256=doc['video'],teacher='yolo26x.pt',teacher_sha256=HASH,imgsz=1920,conf=.1,classes=[2,5,7],tracker=q['cfg'],device='0',
            versions={p:version(p) for p in ('ultralytics','lap','numpy','torch')}|{'opencv-python':cv2.__version__},max_det=1000,gpu=torch.cuda.get_device_name(0))
        obj=dict(clip=c,native_fps=native,fps=native/step,step=step,index=q['idx'],reviewed=doc['rev'],source=settings_used,
            left_out={'doubles':q['dups'],'without a number':q['n']},tracks=q['rows'])
        tag=f"{c}_{30//step}_{int(q['cfg']['fuse_score'])}" if dev else c
        save(tag+'.json',obj)
        if dev:summaries.append(measure(c,obj))
    if dev:save('study_'+c+'.json',summaries)
    print('SAVED',c,len(settings),'variants',flush=True)

def measure(c,obj):
    assert c in ('A','D')
    labels=load_json(LABELS/(c+'.json'))
    views={n:view_of(c,n) for n in labels}
    ids=give_ids(labels,obj['reviewed'],obj['tracks'])
    ok=confirmed(ids)
    obs=[set(),set()]; whole=[set(),set()]
    for i,rows in obj['tracks'].items():
        view=view_of(c,'00001.jpg') # A and D have fixed camera geometry
        for r,b in zip(rows,bands_of(rows,view)):
            if b is None or r[6] not in ok:continue
            obs[b].add(r[6])
            if min(r[0],r[1],view.width-r[2],view.height-r[3])>1:whole[b].add(r[6])
    cov=coverage(ids,views)
    for b,k in enumerate(cov):
        cov[k].update(confirmed_tracks=len(obs[b]),edge_only=len(obs[b]-whole[b]),nonedge_tracks=len(whole[b]))
    return dict(clip=c,fps=obj['fps'],fuse_score=obj['source']['tracker']['fuse_score'],coverage=cov)
def main():
    torch.set_num_threads(2);cv2.setNumThreads(2)
    assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
    print('GPU',torch.cuda.get_device_name(0),flush=True)
    weights=here/'yolo26x.pt'
    if not weights.exists() or sha256(weights)!=HASH:
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','180','https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt','-o',str(weights)],check=True)
    assert sha256(weights)==HASH
    model=YOLO(str(weights))
    save('plan.json',dict(teacher=HASH,development=['A','D'],rates=[10,15,30],fuse=[True,False],edge_margin_px=1,
        reference_only=['eval','eval2'],fixed_reference='native FPS, default BoT-SORT, fuse_score=True',official_decision=False))
    shutil.copyfile(Path(__file__),OUT/'tracknight.py')
    for c in ['A','D','eval','eval2']:
        replay(c,predict(c,model))
    save('DONE.json',{p.name:sha256(p) for p in OUT.iterdir() if p.is_file() and p.name!='DONE.json'})
    print('ALL FOUR COMPLETE',flush=True)
if __name__=='__main__':main()
