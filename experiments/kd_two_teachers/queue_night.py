'''Paired A–D extension. Each worker trains just one fold in a fresh process.'''
import json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"src"))
from avd.common import digest, load_json, sha256
from avd.kdrun import Plan, problems_of, protocol, run_id, environment, FILES
from avd.teachers import MODES, HASHES, active
from avd.merging import check_predictions, with_reference
from avd.selection import score, report

def atomic(path,text):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_text(text)
    tmp.replace(path)

def read_run(folder,conf_id=None):
    errors=problems_of(folder,conf_id)
    if errors: raise ValueError(errors)
    rec=load_json(folder/"record.json")
    c=rec['held_out']
    assert rec['parameters']==474131 and not rec['seen_in_training'] and c in list("ABCD")
    assert rec['predicted_clips']==[c] and c not in rec['fold']['clips'] and rec['seed']==0
    preds=load_json(folder/"predictions.json")
    check_predictions(folder.name,c,preds,.01)
    return rec,with_reference(c,preds[c])

def check_new(folder,pid):
    r,frames=read_run(folder,pid)
    v=r['variant']
    assert r['teacher']['schedule']==[active(v,e,40) for e in range(40)]
    assert r['teacher']['unchanged'] and r['teacher']['sha256']=={k:HASHES[k] for k in ("m" if v=="m" else "mx")}
    assert len(r["batch_fingerprints"])==len(load_json(folder/'epochs.json'))==40
    return r,frames

def summarize(out,pid):
    data={}
    refs={}
    results={}
    for v in ('control','kd',*MODES):
        home=root/'baseline' if v in ('control','kd') else out
        rows={}; notes=[]; times=0
        for c in "ABCD":
            f=home/'runs'/run_id(v,c,0)
            if not (f/'record.json').exists():continue
            r,frames=read_run(f) if home!=out else check_new(f,pid)
            if v=='control': refs[c]=r
            ref=refs[c]
            for key in ('initial_weights','batch_fingerprints','fold','rule_code','environment'):
                if r[key]!=ref[key]: notes.append(c+' '+key)
            for key in ('settings','tiles_digest','inference','golden_sha256','labels_sha256','base_variant','arch','checkpoint'):
                assert r['protocol'][key]==ref['protocol'][key],key
            if r['recoveries']:notes.append(c+' recovery')
            rows[c]=frames
            times+=r['train_seconds']
        if len(rows)!=4:continue
        s=score({0:rows})
        results[v]=dict(own=report({0:rows},s['conf']),common=report({0:rows},.08),
                        checks=notes,train_seconds=times,curve=s['curve'])
    atomic(out/'comparison.json',json.dumps(results,indent=2,allow_nan=False))
    lines=['variant,conf,mean_F1,AP50,F1_at_008,seconds,pairing']
    for v,d in results.items():
        q=d['own']
        lines.append(f"{v},{q['conf']},{q['mean_band_f1']:.6f},{q['ap'][0]:.6f},{d['common']['mean_band_f1']:.6f},{d['train_seconds']:.1f},"+('|'.join(d['checks']) or 'OK'))
    atomic(out/'summary.csv','\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)

def main():
    out=Path(sys.argv[1])
    proto=protocol(Plan())
    pid=digest(proto)
    out.mkdir(parents=True,exist_ok=True)
    (out/'logs').mkdir(exist_ok=True)
    info={'protocol':proto,'protocol_id':pid,'env':environment("0"),'modes':MODES,'baseline':'a6feda3e0b07'}
    if (out/'protocol.json').exists():
        assert load_json(out/'protocol.json')['protocol_id']==pid
    atomic(out/'protocol.json',json.dumps(info,indent=2))
    print('Environment',info['env'],flush=True)
    summarize(out,pid)
    todo=[(v,c) for v in MODES for c in 'ABCD']
    if os.getenv('KD_CHECK_ONLY')=='1':return
    assert info['env']['gpu']=='NVIDIA L4',info['env']
    for k,h in HASHES.items():
        assert sha256(root/'models'/f'yolo26{k}.pt')==h
    done=[];failed=[]; stamp=str(int(time.time()))
    def status(now):
        atomic(out/'status.json',json.dumps(dict(completed=done,failed=failed,now=now,utc=time.strftime('%FT%TZ',time.gmtime())),indent=2))
    for i,(v,c) in enumerate(todo,1):
        name=run_id(v,c,0)
        target=out/'runs'/name
        if (target/'record.json').exists() and not problems_of(target,pid):
            check_new(target,pid);done.append(name);print('SKIP',name,flush=True);continue
        log=out/'logs'/f'{name}-{stamp}.log'
        print(f'[{i}/16] {name}',flush=True);status(name)
        try:
            cmd=[sys.executable,'-u',str(root/'run_one.py'),v,c,str(root/'work'),str(root/'models')]
            with log.open('w') as file, subprocess.Popen(cmd,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as p:
                for line in p.stdout:
                    file.write(line)
                    if line.startswith('PROGRESS'):
                        file.flush()
                        epoch=int(line.split()[3])
                        if epoch==1 or epoch%5==0:print(name,line.strip(),flush=True);status(name+' '+line.strip())
                if p.wait():raise RuntimeError(log.read_text()[-1600:])
            src=root/'work'/'runs'/name
            check_new(src,pid)
            if target.exists():target.rename(out/'logs'/(name+'-incomplete-'+stamp))
            target.mkdir(parents=True)
            for file in [*FILES,'record.json']:shutil.copyfile(src/file,target/file)
            check_new(target,pid)
            done.append(name);print('SAVED',name,flush=True)
        except Exception as e:
            print('FAILED',name,repr(e),flush=True)
            failed.append(name)
        status('between runs')
        if i%4==0:
            try:summarize(out,pid)
            except Exception as e:print('Summary warning',repr(e),flush=True)
        if len(failed)>=2 and not done:break
    status('packing')
    summarize(out,pid)
    dest=out/('night_complete.zip' if len(done)==16 else 'night_partial.zip')
    tmp=root/dest.name
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['protocol.json','summary.csv','comparison.json']:z.write(out/f,f)
        for n in done:
            for f in [*FILES,'record.json']:z.write(out/'runs'/n/f,'runs/'+n+'/'+f)
        for f in ['queue_night.py','run_one.py','prepare.py','src/avd/teachers.py','src/avd/training.py','src/avd/kdrun.py']:z.write(root/f,'source/'+f)
    with zipfile.ZipFile(tmp) as z:assert z.testzip() is None
    shutil.copyfile(tmp,dest)
    assert sha256(tmp)==sha256(dest)
    status('complete' if len(done)==16 else 'incomplete')
    print(len(done),'of 16',dest,sha256(dest),flush=True)
    if len(done)!=16:raise RuntimeError(failed)
if __name__=='__main__':main()
