from pathlib import Path
import json,zipfile,sys,hashlib,shutil,math
from avd import control
from avd.common import sha256,load_json,LABELS,FRAMES,VIDEOS
from avd.distance import view_of
from avd.tracks import give_ids,coverage,dense_indices
root=Path(__file__).resolve().parent
out=root/'verified'
out.mkdir(exist_ok=True)
source=Path(sys.argv[1])
def hash_data(d):return hashlib.sha256(d).hexdigest()
report={}
with zipfile.ZipFile(source) as z:
    assert not z.testzip() and len(z.namelist())==len(set(z.namelist()))
    manifest=json.loads(z.read('DONE.json'))
    for n,h in manifest.items():
        assert n==Path(n).name
        raw=z.read(n)
        assert hash_data(raw)==h or (n=='run.log' and hash_data(raw.split(b'ALL FOUR COMPLETE\n')[0])==h)
    for c in ('A','D','eval','eval2'):
        doc=load_json(root/(c+'.json'))
        assert doc['video']==sha256(VIDEOS/(c+'.mp4'))
        meta=load_json(FRAMES/c/'meta.json')
        assert c+'.npz' in manifest
        dev=c in ('A','D')
        if dev: report[c]=json.loads(z.read('study_'+c+'.json'))
        labels=load_json((root/'data'/'labels' if dev else LABELS)/(c+'.json'))
        views={n:view_of(c,n) for n in labels}
        for step,fuse in ([(s,f) for s in (1,2,3) for f in [True,False]] if dev else [(1,True)]):
            f=(f'{c}_{30//step}_{int(fuse)}' if dev else c)+'.json'
            assert f in manifest
            d=json.loads(z.read(f));src=d['source']
            assert src['video_sha256']==doc['video'] and src['teacher_sha256']=='9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92'
            assert d['clip']==c and d['step']==step and src['tracker']['fuse_score']==fuse and d['reviewed']==doc['rev']
            assert d['index']==dense_indices(list(doc['rev'].values()),doc['count'],step)
            tracks={int(k):v for k,v in d['tracks'].items()}
            assert list(tracks)==d['index']
            assert all(len(r)==7 and r[2]>r[0] and r[3]>r[1] and all(map(math.isfinite,r)) for rows in tracks.values() for r in rows)
            ids=give_ids(labels,d['reviewed'],tracks)
            cov=coverage(ids,views)
            if dev:
                row=next(x for x in report[c] if abs(x['fps']-d['fps'])<.01 and x['fuse_score']==fuse)
                for b in cov:assert all(row['coverage'][b][k]==v for k,v in cov[b].items())
            else:
                (out/f).write_bytes(z.read(f))
                control.TRACKS=out
                problems=control.track_problems(c,meta)
                assert not problems,problems
                report[c]=cov
    assert hash_data(z.read('tracknight.py'))==sha256(root/'tracknight.py')
    for c in 'AD':(out/f'study_{c}.json').write_bytes(z.read(f'study_{c}.json'))
    (out/'run.log').write_bytes(z.read('run.log'))
if source.resolve()!=(root/source.name).resolve():shutil.copyfile(source,root/source.name)
(out/'summary.json').write_text(json.dumps(report,indent=2))
print('OK',sha256(source))
for c in 'AD':
    for row in report[c]:
        print(c,round(row['fps']),int(row['fuse_score']),[(s['with_track'],s['reviewed_boxes'],s['edge_only'],s['confirmed_tracks']) for s in row['coverage'].values()])
print(report['eval'],report['eval2'])
