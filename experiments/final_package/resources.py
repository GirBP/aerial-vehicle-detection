from pathlib import Path
import json,hashlib,zipfile,io,shutil,os
P=Path(os.environ['P']); O=Path(os.environ['O']); H=O/'kd_results_a6feda3e0b07'
K=Path('kit')
def copy(src,dst):
 dst=K/dst;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
def write(dst,b):
 dst=K/dst;dst.parent.mkdir(parents=True,exist_ok=True); dst.write_bytes(b)
for f in ['selection.json']:
 copy(H/'results/kd'/f,'results/kd/'+f)
copy(H/'results/final/model.json','results/final/model.json')
copy(H/'weights/vehicle_wide.pt','weights/vehicle_wide.pt')
copy(P/'runs/scenes/weights/g1/last.pt','weights/g1.pt')
copy('test/g1_fit.json','evidence/g1_fit.json')
copy(O/'night_review/models.csv','evidence/validation.csv')
copy(O/'kd_night/teachers.py','overlay/teachers.py')
copy(P/'results/label_accounting.md','evidence/label_accounting.md')
for f in ['configs/control.json','src/avd/control.py','src/avd/tracks.py','src/avd/draw.py','src/evaluate.py','src/evaluate_ttfd.py','src/final_table.py','src/freeze_decision.py','src/render_demo.py']:
 copy(P/f,f)
a=zipfile.ZipFile(H/'avd_kd_results_full-a6feda3e0b07.zip')
part=zipfile.ZipFile(io.BytesIO(a.read('kd_partall_full-a6feda3e0b07.zip')))
final=zipfile.ZipFile(io.BytesIO(a.read('kd_final_kd_full-a6feda3e0b07.zip')))
multi=zipfile.ZipFile(O/'night_review/night_complete.zip')
for z in [part,multi]:
 for n in z.namelist():
  if n.startswith('runs/') and n.endswith(('predictions.json','record.json')):
   write('evidence/'+n,z.read(n))
for n in ('record.json','epochs.json','results.csv'):
 write('evidence/kd_none_s0/'+n,final.read('runs/kd_none_s0/'+n))
raw=zipfile.ZipFile(P/'colab/avd_kd_package.zip')
for m in ['training','kdrun']:
 n='src/avd/'+m+'.py'
 prev=(O/'kd_night/test'/n).read_text()
 ref=json.loads(multi.read('runs/m_then_x_noA_s0/record.json'))['protocol']['code'][n]
 assert hashlib.sha256(prev.encode()).hexdigest()==ref, m
 if m=='kdrun':
  assert 'or not held_out or' in prev
  prev=prev.replace('or not held_out or','or held_out or')
 write('overlay/'+m+'.py',prev.encode())
for a in ['control','m_then_x']:
 r=json.loads((K/'evidence/runs'/f'{a}_noA_s0'/'record.json').read_text())
 print(a,r['protocol']['settings'],r['held_out'],r['parameters'])
write('parts.json',Path('parts.json').read_bytes())
