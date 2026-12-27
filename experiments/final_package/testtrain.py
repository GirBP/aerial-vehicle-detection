import sys,shutil,os,zipfile,subprocess
from pathlib import Path
for m in ['control','m_then_x']:
 d=Path('test')/m;d.mkdir(parents=True,exist_ok=True)
 zipfile.ZipFile(Path(os.environ['P'])/'colab/avd_kd_package.zip').extractall(d)
 if m=='m_then_x':
  shutil.copytree('kit/overlay',d/'src/avd',dirs_exist_ok=True)
  (d/'models').mkdir(exist_ok=True)
  for t,f in zip('mx',[Path(os.environ['O'])/'kd_night/yolo26m.pt',Path(os.environ['P'])/'models/yolo26x.pt']):
   if not (d/f'models/yolo26{t}.pt').exists():(d/f'models/yolo26{t}.pt').symlink_to(f)
 with (d/'log.txt').open('w') as fp:
  r=subprocess.run([sys.executable,'-u',str(Path('kit/train_full.py').resolve()),m,'--local-smoke'],cwd=d,stdout=fp,stderr=subprocess.STDOUT,env={**os.environ,'YOLO_OFFLINE':'true'})
 print(r.returncode,m,(d/'log.txt').read_text()[-760:],flush=True)
