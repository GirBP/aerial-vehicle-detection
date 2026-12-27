"""Offline integration test with 2 artificial clips, 2 miniature training records and mocked detections. Outside release."""
import tempfile,json,os,sys,zipfile,shutil,hashlib,cv2,numpy as np,subprocess,time
from pathlib import Path
F=Path.cwd()
qa=Path(tempfile.mkdtemp(prefix='qa-',dir=F/'test'));(F/'test/latest').write_text(str(qa))
root=qa/'work';shutil.copytree('kit',root)
with zipfile.ZipFile(os.environ['P']+'/colab/avd_kd_package.zip') as z:z.extractall(root)
os.environ.update(AVD_OUTPUT=str(qa/'drive'),AVD_RELEASE='offline-test',YOLO_OFFLINE='true')
(qa/'drive').mkdir()
(qa/'materials').mkdir()
for t in 'mx':(qa/'materials'/f'teachers-{t}.pt').symlink_to(F/f'test/materials/teachers-{t}.pt')
x=qa/'fakes'
def dump(p,d):
 p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(d))
spec={}
for c in ('eval','eval2'):
 w,h=640,360
 video=x/'data/videos'/f'{c}.mp4';video.parent.mkdir(parents=True,exist_ok=True)
 v=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),6,(w,h))
 for j in range(24):v.write(np.full((h,w,3),j*9,np.uint8))
 v.release(); assert video.stat().st_size<200000
 cap=cv2.VideoCapture(str(video))
 boxes=[[200,100,240,120]]+([[410,130,416,134]] if c=='eval2' else [])
 images=x/'data/frames'/c;images.mkdir(parents=True)
 rev={};labels={};st={};tr={}
 for j in range(24):
  ok,im=cap.read();assert ok
  tr[str(j)]=[b+[.9,2,i+1] for i,b in enumerate(boxes)]
  if j%6==3:
   n=f'{j//6+1:05d}.jpg';cv2.imwrite(str(images/n),im)
   labels[n]=[b+[1.,0.] for b in boxes]
   rev[n]=j;st[n]=dict(reviewed=True,boxes=[dict(b=b) for b in boxes])
 cap.release()
 spec[c]={'first':1,'last':4}
 dump(images/'meta.json',dict(n=4,native_fps=6,fps=1,width=w,height=h))
 dump(x/'data/labels'/f'{c}.json',labels);dump(x/'data/review'/f'{c}.json',st)
 dump(x/'data/tracks'/f'{c}.json',dict(clip=c,native_fps=6,fps=6,step=1,index=list(range(24)),reviewed=rev,tracks=tr,source=dict(teacher_sha256='9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92',video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),tracker={'fuse_score':True})))
dump(root/'configs/control.json',spec)
ref=qa/'materials/reference.zip'
with zipfile.ZipFile(ref,'w') as z:
 for p in x.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(x))
parts=json.loads((root/'parts.json').read_text());parts['reference.zip']['sha256']=hashlib.sha256(ref.read_bytes()).hexdigest();dump(root/'parts.json',parts)
sys.path.insert(0,str(root));os.chdir(root)
import experiment as e
e.GPU='cpu';e.CACHE.mkdir()
e.verify_bundle();e.verify_validation()
normal=e.validate_training
def tiny(m):
 if m=='kd':return normal(m)
 d=e.train_record(m)
 assert not e.problems_of(d) and e.read(d/'record.json')['protocol']['smoke']
 return {'initial_weights':True,'batch_fingerprints':True,'environment':False,'recoveries':0,'seconds':1.0}
e.validate_training=tiny
for m in ('control','m_then_x'):
 d=e.train_record(m)
 shutil.copytree(F/'test'/m/'local/runs'/d.name,d)
 e.commit('train_'+m,d.iterdir());shutil.rmtree(d);e.training(m)
e.lock_models();e.open_reference()
def dummy(model,img,device,config):
 assert img.shape[0]==360 and img.shape[1]==640
 return ([[600,300,720,360,.8],[180,300,300,360,.7]] if img.mean()>20 else []),3.
e.predict_frame=dummy;e.ev.predict_frame=dummy
e.predict_all()
e.measure_all()
import report
report.publish(e)
print('verify cached replay')
e.lock_models();e.open_reference();e.predict_all();e.measure_all()
d=qa/'drive'
for f in ['submission','full_comparison']:
 dest=qa/f
 with zipfile.ZipFile(d/(f+'.zip')) as z:z.extractall(dest)
 subprocess.run([sys.executable,'recount.py'],cwd=dest,check=True)
print('INTEGRATION OK',qa)
