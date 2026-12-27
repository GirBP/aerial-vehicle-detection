"""Final AVD comparison. A–D for all choices, then a locked read of the two references."""
from pathlib import Path
from datetime import datetime, timezone
import collections, hashlib, json, os, shutil, subprocess, sys, time, zipfile, tempfile
import math, numpy as np, cv2
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'src'))
from avd.common import ROOT, TRAIN_CLIPS, EVAL_CLIPS, GOLDEN, LABELS, FRAMES, VIDEOS, BAND_NAMES, load_json as read, sha256 as sha, digest
from avd.detector import check_budget, Inference, predict_frame
from avd.distance import view_of, HFOV_DEG, TILT_DEG, VEHICLE_M
from avd import control, tracks, selection
from avd.kdrun import problems_of, check_versions, environment, rule_code
from avd.review_boxes import upright
from avd.trainset import tiles_digest
from avd.images import read_image
from avd.metrics import average_precision
import evaluate as ev, evaluate_ttfd as tm

CLIPS=EVAL_CLIPS
MODES=('kd','control','m_then_x','g1')
CONF={'kd':.11,'control':.08,'m_then_x':.12,'g1':.36}
FILES={'kd':'vehicle_wide.pt','control':'control.pt','m_then_x':'m_then_x.pt','g1':'g1.pt'}
GPU='0'
XHASH='9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92'
MODELS=ROOT/'weights'
OUT=ROOT/'results'
FINAL=OUT/'final'
SRC=ROOT/'src'
SEL=OUT/'kd/selection.json'
E=ROOT/'evidence'
LOCK=OUT/'protocol.json'
MAT=ROOT.parent/'materials'
DRIVE=Path(os.environ['AVD_OUTPUT'])
CACHE=DRIVE/'stages'
RELEASE=os.environ['AVD_RELEASE']
def folder(m):
    return FINAL if m=='kd' else OUT/'comparisons'/m
def weight(m):
    return MODELS/FILES[m]
def need(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')
def put(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.part')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2))
    os.replace(tmp,p)
def status(stage,msg):
    print(msg,flush=True)
    put(DRIVE/'status.json',dict(stage=stage,message=msg,utc=now(),release=RELEASE))
def transfer(src,dest):
    dest.parent.mkdir(exist_ok=True,parents=True)
    temp=dest.with_name(dest.name+'.part')
    shutil.copyfile(src,temp)
    need(sha(temp)==sha(src),'Copy failed '+str(dest))
    os.replace(temp,dest)
def pack(path,files,tag):
    paths=sorted({p for p in files if p.is_file()})
    need(paths,'Empty package')
    sums={p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for p,n in zip(paths,sums):z.write(p,n)
        z.writestr('_receipt.json',json.dumps(dict(release=RELEASE,tag=tag,sha256=sums),sort_keys=True))
    return sums
def restore(path,tag):
    with zipfile.ZipFile(path) as z:
        r=json.loads(z.read('_receipt.json'))
        files=r['sha256']
        need(r['release']==RELEASE and r['tag']==tag and files and
             set(z.namelist())==set(files)|{'_receipt.json'},'Invalid stage '+tag)
        for k,v in files.items():
            p=ROOT/k
            need(p.resolve().is_relative_to(ROOT) and k.startswith(('results/','weights/','evidence/')),'Unexpected cached path')
            buf=z.read(k)
            need(hashlib.sha256(buf).hexdigest()==v,'Corrupt stage '+tag)
            if p.exists():
                need(sha(p)==v,'Local state differs. Use Run all in a fresh runtime.')
            else:
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(buf)
def cached(tag):
    target=CACHE/(tag+'.zip')
    if not target.exists(): return False
    restore(target,tag)
    print('✓ Збережений етап',tag,flush=True)
    return True
def commit(tag,paths):
    path=ROOT.parent/(tag+'.zip')
    pack(path,paths,tag)
    target=CACHE/path.name
    need(not target.exists(),'Another runtime already committed '+tag)
    transfer(path,target)
    print('✓ Drive',tag,flush=True)
def train_record(m):
    return E/'kd_none_s0' if m=='kd' else OUT/'training'/f'{m}_none_s0'
def verify_bundle():
    check_versions()
    for name,expected in read(ROOT/'MANIFEST.json')['files'].items():
        need(sha(ROOT/name)==expected,'File mismatch '+name)
    need(ROOT==BASE,'Source path mismatch')
    errors=control.acceptance_problems(weight('kd'),FINAL/'model.json',SEL)
    need(not errors,errors)
    need(sha(weight('g1'))=='0ec6939deef4acf3293b2b62aad294683a85351b50a9cacba0ee73556cfdb367','G1 hash')
    need(sha(weight('kd'))=='bdf4a6be1a391e27d71e088ce30c95a0f286083dbd976655a71bfb2af57e50f0','KD hash')
    need(sha(MAT/'teachers-x.pt')==XHASH,'teacher x')
    need(set(read(GOLDEN))==set(TRAIN_CLIPS),'A–D required')
    for m in ['kd','g1']:
        model_info(m)
    spec=read(SEL)
    need(spec['conf']==CONF['kd'] and spec['winner']=='kd' and spec['inference']==Inference().as_dict(),'Selection mismatch')
    need(sha(SEL)==read(FINAL/'model.json')['selection']['sha256'],'selection hash')
    expected=read(train_record('kd')/'record.json')
    need(expected['protocol_id']==spec['protocol_id'] and expected['fold']['digest']==tiles_digest(ROOT/'data/yolo_v2')
         and expected['protocol']['golden_sha256']==sha(GOLDEN) and expected['rule_code']==rule_code(),'A–D data or metrics changed')
    for f,h in expected['protocol']['code'].items():need(sha(ROOT/f)==h,'Source mismatch '+f)
    need(expected['protocol']['labels_sha256']=={c:sha(LABELS/(c+'.json')) for c in TRAIN_CLIPS},'Training labels changed')
    need(expected['protocol']['settings']['epochs']==40 and expected['protocol']['checkpoint']=='last','training plan')
def model_info(m):
    from ultralytics import YOLO
    y=YOLO(str(weight(m)))
    n=check_budget(y.model)
    need(n==474131 and y.names=={0:'vehicle'},f'{m}: budget or class')
    return dict(parameters=n,weight=FILES[m],sha256=sha(weight(m)),conf=CONF[m],role='primary' if m=='kd' else 'external' if m=='g1' else 'comparison')
def verify_validation():
    golden=read(GOLDEN)
    data={}
    for mode in ('control','kd','m','m_then_x','x_then_m','joint'):
        folds={}
        for c in TRAIN_CLIPS:
            d=E/'runs'/f'{mode}_no{c}_s0'
            r=read(d/'record.json')
            pred=read(d/'predictions.json')
            need(r['status']=='done' and r['variant']==mode and r['held_out']==c and r['seed']==0 and not r['seen_in_training'] and
                 r['fold']['clips']==sorted(set(TRAIN_CLIPS)-{c}) and set(pred)=={c} and set(pred[c])==set(golden[c]) and
                 sha(d/'predictions.json')==r['files']['predictions.json'] and r['rule_code']==rule_code(),'Invalid validation split')
            folds[c]=ev.frames_of(c,pred[c])
        data[mode]=folds
    g=read(E/'g1_fit.json')['frames']
    for c in TRAIN_CLIPS:
        need(len(g[c])==len(golden[c]),'G1 calibration')
        for fr,n in zip(g[c],sorted(golden[c])):
            v=view_of(c,n)
            scale=1920/max(v.width,v.height)
            need(np.allclose(fr['gt'],np.asarray(read(LABELS/(c+'.json'))[n])[:,:4]*scale),'G1 reference changed')
    data['g1']=g
    rows={}
    for mode,frames in data.items():
        fit=selection.score({0:frames})
        ap=average_precision([f for c in TRAIN_CLIPS for f in frames[c]])
        rows[mode]={'conf':fit['conf'],'F1':fit['mean_band_f1'],'AP50':ap,'data':'A–D external calibration' if mode=='g1' else 'A–D LOVO'}
        if mode in CONF:need(fit['conf']==CONF[mode],'Unexpected threshold for '+mode)
    need(max((k for k in rows if k!='g1'),key=lambda k:rows[k]['F1'])=='kd','Winner mismatch')
    put(OUT/'validation.json',rows)
    print('Підтверджено 24 відкладені частини та окрему калібровку G1.')
    for m in MODES:print(m,rows[m])
def training(m):
    need(m in ('control','m_then_x'),'Unknown variant')
    tag='train_'+m
    if not cached(tag):
        need(not (CACHE/'lock.zip').exists(),'Missing training step after freeze, refusing to retrain')
        need(not LOCK.exists() and not (VIDEOS/'eval.mp4').exists(),'Training after test is forbidden')
        status(tag,'Навчання '+m+' · A–D · 40 епох')
        work=Path(tempfile.mkdtemp(prefix=m+'_',dir=ROOT.parent))
        with zipfile.ZipFile(MAT/'abcd.zip') as z:z.extractall(work)
        if m=='m_then_x':
            shutil.copytree(ROOT/'overlay',work/'src/avd',dirs_exist_ok=True)
            (work/'models').mkdir()
            for t in 'mx':shutil.copyfile(MAT/('teachers-'+t+'.pt'),work/'models'/('yolo26'+t+'.pt'))
        logfile=work/'train.log'
        with logfile.open('w') as log:
            env={**os.environ,'PYTHONPATH':str(work/'src'),'YOLO_OFFLINE':'true'}
            cmd=[sys.executable,'-u',str(ROOT/'train_full.py'),m]
            with subprocess.Popen(cmd,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as proc:
                for line in proc.stdout:
                    log.write(line)
                    if 'AVD |' in line:
                        msg=line[line.index('AVD |'):].strip()
                        if 'ETA' in msg:status(tag,msg)
                        else:print(msg,flush=True)
            rc=proc.returncode
        if rc:
            transfer(logfile,DRIVE/(tag+'_error.log'))
            raise RuntimeError(logfile.read_text()[-1800:])
        src=work/'local/runs'/f'{m}_none_s0'
        dst=train_record(m)
        shutil.copytree(src,dst,dirs_exist_ok=True)
        shutil.copyfile(logfile,dst/'train.log')
        validate_training(m)
        commit(tag,dst.iterdir())
    validate_training(m)
    shutil.copyfile(train_record(m)/'weights.pt',weight(m))
def validate_training(m):
    d=train_record(m)
    if m!='kd':
        err=problems_of(d)
        need(not err,err)
    r=read(d/'record.json')
    base=read(train_record('kd')/'record.json')
    p=r['protocol']
    need(r['variant']==m and r['status']=='done' and not r['held_out'] and r['seed']==0 and r['seen_in_training'] and
         r['fold']==base['fold'] and r['fold']['clips']==TRAIN_CLIPS and r['fold']['tiles']==569 and
         len(r['batch_fingerprints'])==len(read(d/'epochs.json'))==40 and r['parameters']==474131 and
         not p['smoke'] and r['rule_code']==rule_code(),'Not a complete A–D run: '+m)
    for k in ('arch','checkpoint','settings','base_variant','inference','tiles_digest','golden_sha256','labels_sha256','selection_rule'):
        need(p[k]==base['protocol'][k],m+' changed '+k)
    if m=='control':need(r['teacher'] is None and r['protocol_id']==base['protocol_id'],'Control training drift')
    if m=='m_then_x':
        t=r['teacher']
        need(t['unchanged'] and t['schedule']==['m']*20+['x']*20 and t['sha256']=={'m':sha(MAT/'teachers-m.pt'),'x':XHASH},'Wrong teachers')
        need(p['kd']==read(E/'runs/m_then_x_noA_s0/record.json')['protocol']['kd'],'KD recipe mismatch')
    return {k:r[k]==base[k] for k in ['initial_weights','batch_fingerprints','environment']}|{'recoveries':r['recoveries'],'seconds':r['train_seconds']}

def lock_models():
    verify_bundle()
    training_checks={m:validate_training(m) for m in MODES if m!='g1'}
    table={m:model_info(m) for m in MODES}
    val=read(OUT/'validation.json')
    for m in MODES:need(val[m]['conf']==CONF[m],m)
    spec=dict(primary='kd',candidates=table,training_checks=training_checks,release=RELEASE,eval_clips=CLIPS,
              validation_sha256=sha(OUT/'validation.json'),selection_sha256=sha(SEL),
              inference=Inference().as_dict(),match_iou=.5,seed=0,checkpoint='last',epochs=40,
              calibration='mean of two band F1 values, 0.01-0.99, ties to higher threshold, A-D only',
              reference_sha256=read(ROOT/'parts.json')['reference.zip']['sha256'],runtime=environment(GPU))
    if not cached('lock'):
        need(not (VIDEOS/'eval.mp4').exists(),'Reference already open')
        put(LOCK,{**spec,'utc':now()})
        commit('lock',[LOCK])
    frozen=read(LOCK)
    need(all(frozen[k]==v for k,v in spec.items()),'Frozen plan or GPU environment changed. Resume with the same GPU type.')
    transfer(LOCK,DRIVE/'protocol.json')
    for m in table: print(m,table[m])
    print('Основна модель незмінна · Wide KD x ·',sha(LOCK))
def verify_lock():
    plan=read(LOCK)
    need(plan['release']==RELEASE and plan['primary']=='kd' and plan['inference']==Inference().as_dict() and
         plan['reference_sha256']==read(ROOT/'parts.json')['reference.zip']['sha256'] and
         plan['selection_sha256']==sha(SEL) and plan['validation_sha256']==sha(OUT/'validation.json') and
         sha(LOCK)==sha(DRIVE/'protocol.json'),'Protocol drift')
    for m in MODES:
        a=plan['candidates'][m]
        need(a['conf']==CONF[m] and a['weight']==FILES[m] and a['sha256']==sha(weight(m)) and a['parameters']<500000,'Locked weights '+m)
    return plan
def flat(a):
    return a-a.mean()
def verify_reference():
    total={b:0 for b in BAND_NAMES}
    audit={}
    for c in CLIPS:
        issues=control.clip_problems(c,video=True,tracks=True)
        need(not issues,issues)
        names=control.measured_names(c)
        lab=read(LABELS/(c+'.json'));state=read(ROOT/'data/review'/(c+'.json'))
        meta=read(FRAMES/c/'meta.json')
        need(set(lab)==set(state)==set(names),'Frame mismatch '+c)
        for n in names:
            expected=[[round(x,2) for x in upright(b,meta['width'],meta['height'])] for b in state[n]['boxes']]
            need(state[n]['reviewed'] and expected==[b[:4] for b in lab[n]],'Review/export mismatch '+n)
        t=read(control.TRACKS/(c+'.json'))
        need(t['clip']==c and t['source']['teacher_sha256']==XHASH and t['step']==1 and t['source']['tracker']['fuse_score'] is True,'Tracker mismatch')
        inds=[t['reviewed'][n] for n in names]
        need(all(a<b for a,b in zip(inds,inds[1:])),c+' timestamps')
        snaps=[flat(tracks.thumb(img)) for _,img in tracks.video_frames(VIDEOS/(c+'.mp4'))]
        actual=tracks.locate([flat(tracks.thumb(read_image(FRAMES/c/n))) for n in names],snaps)
        need(actual==inds and t['index']==tracks.dense_indices(inds,len(snaps),1),f'Temporal alignment {c}: {len(snaps)} frames, {[(i,a) for i,a in zip(inds,actual) if i!=a]}')
        traj={int(i):q for i,q in t['tracks'].items()}
        need(list(traj)==t['index'] and all(len({r[6] for r in v})==len(v) for v in traj.values()),'ID duplication')
        ids=tracks.give_ids(lab,t['reviewed'],traj)
        cov=tracks.coverage(ids,{n:view_of(c,n) for n in names})
        for b,v in cov.items():total[b]+=v['with_track']
        audit[c]=dict(coverage=cov,n_labels=sum(map(len,lab.values())),n_frames=len(lab),native_frames=len(snaps),
                      reference_sha=sha(LABELS/(c+'.json')),frame_ids=inds)
        print(c,len(names),'контрольних кадрів зіставлено з відео. Рамок',audit[c]['n_labels'],flush=True)
    need(min(total.values())>0,'No confirmed tracks in a distance band')
    return audit
def check_decision(m):
    lock=verify_lock()
    p=folder(m)/'decision.json'
    d=control.load_decision(p)
    need(d.raw['protocol_sha256']==sha(LOCK) and d.raw['model_key']==m and d.weights.resolve()==weight(m).resolve() and
         d.conf==lock['candidates'][m]['conf'] and d.inference.as_dict()==lock['inference'] and
         d.weights_sha256==lock['candidates'][m]['sha256'] and d.raw['matching']=={'iou':.5,'one_to_one':True},'Decision mismatch '+m)
    if m=='kd':
        need(d.raw['chosen_by']==control.choice_of(SEL),'Model selection')
        need(not control.acceptance_problems(weight(m),FINAL/'model.json',SEL),'Model acceptance failed')
    control.preflight(d,CLIPS,video=True,tracks=True)
    return d
def open_reference():
    plan=verify_lock()
    p=MAT/'reference.zip'
    need(sha(p)==plan['reference_sha256'],'Reference checksum')
    with zipfile.ZipFile(p) as z:
        need(all(n.startswith('data/') and not '..' in Path(n).parts for n in z.namelist()),'Unexpected reference paths')
        z.extractall(ROOT)
    audit=verify_reference()
    evidence=OUT/'reference_audit.json'
    if not cached('decisions'):
        put(evidence,audit)
        for m in MODES:
            dest=folder(m)/'decision.json'
            choice=control.choice_of(SEL) if m=='kd' else plan['candidates'][m]
            control.freeze(dest,weight(m),CONF[m],Inference(),CLIPS,also=[LOCK,evidence,SEL,FINAL/'model.json',OUT/'validation.json',
                    ROOT/'experiment.py',ROOT/'report.py',*(ROOT/'data/review'/(c+'.json') for c in CLIPS)],
                rehearsal=False,frozen_at=now(),model_key=m,protocol_sha256=sha(LOCK),chosen_by=choice,matching=dict(iou=.5,one_to_one=True),
                distance=dict(hfov_deg=HFOV_DEG,vehicle_m=VEHICLE_M,tilt_deg={c:TILT_DEG[c] for c in CLIPS}),
                reference_boxes={c:control.band_counts(c) for c in CLIPS})
        commit('decisions',[evidence,*(folder(m)/'decision.json' for m in MODES)])
    need(audit==read(evidence),'Reference drift')
    for m in MODES:check_decision(m)
    print('✓ Перевірки пройдено. Для всіх чотирьох моделей діє фіксований протокол.')
def video_predictions(model,c,d,indices):
    # A single look-ahead frame overlaps decoding and GPU inference. Never stack a full video in RAM.
    from concurrent.futures import ThreadPoolExecutor
    def stream():
        yield from tracks.video_frames(VIDEOS/(c+'.mp4'),indices)
    it=stream(); data={}; start=time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=pool.submit(next,it,None)
        while True:
            pair=pending.result()
            if pair is None:break
            pending=pool.submit(next,it,None)
            i,img=pair
            pred,s=predict_frame(model,img,GPU,d.inference)
            data[str(i)]={'pred':pred,'scale':s}
            if len(data)%250==0:
                print(f'  {c} · {len(data)}/{len(indices)} · {len(data)/(time.monotonic()-start):.1f} кадр/с',flush=True)
    need(list(data)==list(map(str,indices)),'Missing dense predictions')
    return data
def prediction_file(m,c,dense):
    return folder(m)/('predictions_dense' if dense else 'predictions')/(c+'.json')
def valid_predictions(m,c,d,dense):
    names=tm.stretch(c)[1] if dense else control.measured_names(c)
    boxes=control.finished_clip(prediction_file(m,c,dense),c,sha(d.path),d.inference,GPU,names)
    need(boxes is not None,'Predictions missing')
    for v in boxes.values():
        a=np.asarray(v['pred'],float).reshape(-1,5)
        need(np.isfinite(a).all() and len(a)<=d.inference.max_det and (a[:,2:4]>a[:,:2]).all() and
             (a[:,4]>=d.inference.min_score-1e-7).all() and (a[:,4]<=1).all() and
             np.isclose(v['scale'],1920/max(view_of(c,'00001.jpg')[:2])),'Malformed prediction')
    return boxes
def predict_all():
    import torch
    for m in MODES:
        d=check_decision(m)
        model=None
        for c in CLIPS:
            for dense in (False,True):
                tag=f"{m}_{c}_{'time' if dense else 'boxes'}"
                if not cached(tag):
                    status(tag,'Прогноз · '+tag)
                    if model is None:model=control.load_detector(d)
                    p=prediction_file(m,c,dense)
                    frames=video_predictions(model,c,d,tm.stretch(c)[1]) if dense else ev.predict_clip(model,c,d,GPU)
                    control.save_atomic(dict(clip=c,decision_sha256=sha(d.path),device=GPU,inference=d.inference.as_dict(),frames=frames),p)
                    valid_predictions(m,c,d,dense)
                    commit(tag,[p])
                    del frames
                else:valid_predictions(m,c,d,dense)
        del model
        import gc
        gc.collect();torch.cuda.empty_cache()
    print('✓ Усі прогнози збережено. Повторний інференс для демонстрації не потрібен.')
def measure_all():
    # Do not display partial results. All model files must be present before aggregation.
    for m in MODES:
        for c in CLIPS:
            for dense in (True,False):need(prediction_file(m,c,dense).is_file(),'Complete the prediction stage first')
    for m in MODES:
        d=check_decision(m)
        frame_data={c:ev.frames_of(c,valid_predictions(m,c,d,False)) for c in CLIPS}
        scores=ev.measure(frame_data,d.conf)
        tt={c:tm.measure_clip(c,valid_predictions(m,c,d,True),d.conf) for c in CLIPS}
        tt['all']=tm.pooled(tt)
        for b in BAND_NAMES:
            for k in ('tp','fp','fn','n_gt'):
                need(sum(scores[c][b][k] for c in CLIPS)==scores['all'][b][k],k)
            need(tt['all']['bands'][b]['tracks']>0,'Empty TTFD band')
            for c in [*CLIPS,'all']:
                need(tt[c]['bands'][b]['reviewed_boxes']==scores[c][b]['n_gt'],'Band denominator')
                need(scores[c][b]['tp']+scores[c][b]['fn']==scores[c][b]['n_gt'],'GT total')
        for name,data in [('metrics',scores),('ttfd',tt)]:
            path=folder(m)/(name+'.json')
            obj={'decision_sha256':sha(d.path),'conf':d.conf,'clips':data}
            if path.exists():need(read(path)==obj,'Metrics changed')
            else:control.save_atomic(obj,path)
    files=[folder(m)/n for m in MODES for n in ('metrics.json','ttfd.json')]
    if not cached('metrics'):commit('metrics',files)
    print('✓ Метрики всіх моделей перевірено та збережено.')
def main():
    cv2.setNumThreads(2)
    stage=sys.argv[1]
    CACHE.mkdir(exist_ok=True,parents=True)
    if stage=='prepare':verify_bundle();verify_validation()
    elif stage in ['control','m_then_x']:training(stage)
    elif stage=='lock':lock_models()
    elif stage=='reference':open_reference()
    elif stage=='predict':predict_all()
    elif stage=='measure':measure_all()
    elif stage=='report':
        import report
        report.publish(sys.modules[__name__])
    else:raise ValueError(stage)
if __name__=='__main__':
    try:main()
    except Exception as e:
        status('error',sys.argv[1]+' · '+str(e)[:800])
        raise

