from pathlib import Path
import os,hashlib,json,zipfile,shutil
P=Path(os.environ['P']);O=Path(os.environ['O']);F=Path.cwd()
H=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def storezip(path, pairs):
 with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for arc,p in pairs:
   assert p.is_file() and not arc.startswith('/') and '..' not in Path(arc).parts
   z.write(p,arc,compress_type=zipfile.ZIP_STORED if p.suffix in ('.mp4','.jpg','.zip') else zipfile.ZIP_DEFLATED)
ref=[]
for c in ['eval','eval2']:
 for f in [f'data/labels/{c}.json',f'data/review/{c}.json',f'data/videos/{c}.mp4',f'data/frames/{c}/meta.json']:
  ref.append((f,P/f))
 ref.extend((p.relative_to(P).as_posix(),p) for p in sorted((P/'data/frames'/c).glob('*.jpg')))
 ref.append((f'data/tracks/{c}.json',O/'ttfd_t4/verified'/f'{c}.json'))
assert H(P/'data/labels/eval2.json')=='dbe059fbea64b26a00e0264d569f025b52b34ed419505db94140cefacffb0b99'
storezip(F/'reference.zip',ref)
train=P/'colab/avd_kd_package.zip'
assert H(train)=='793bc4b7a30645d259c8c34bfbc7cfe1d47b8ac1754be69d672b3483dc734873'
files={}
for tag,path in [('abcd.zip',train),('teachers-m.pt',O/'kd_night/yolo26m.pt'),('teachers-x.pt',P/'models/yolo26x.pt'),('reference.zip',F/'reference.zip')]:
 item=files[tag]=dict(sha256=H(path),parts={})
 with open(path,'rb') as f:
  i=0
  while chunk:=f.read(40*1024**2):
   i+=1;name=tag+'.%03d'%i;(F/'delivery'/name).write_bytes(chunk);item['parts'][name]=hashlib.sha256(chunk).hexdigest()
(F/'parts.json').write_text(json.dumps(files,indent=2))
print(list((k,len(v['parts'])) for k,v in files.items()))
