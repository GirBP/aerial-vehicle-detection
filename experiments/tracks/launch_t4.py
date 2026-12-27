from pathlib import Path
import hashlib, time, subprocess as sp, sys, shutil, zipfile, os, threading
from google.colab import runtime, files
import torch
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
print('Assigned',torch.cuda.get_device_name(0),flush=True)
dst=Path('/content/avd_track_01')
dst.mkdir(exist_ok=True)
archive=Path('/content/clips_t4.zip')
script=Path('/content/tracknight.py')
def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for p,h in [(archive,'d7d83f9bc782604f5301b82a44988ce11726de6b345ce9e68504ef33592ab208'),(script,'81711ad6d148d2fede072bf34bcd7a443f33c85b731145f078e49bc1db84be77')]:
    assert checksum(p)==h, f'Incomplete upload: {p}'
with zipfile.ZipFile(archive) as z:z.extractall(dst)
shutil.copyfile(script,dst/'tracknight.py')
start=time.monotonic()
def release():
    runtime.unassign()
if 't4_cutoff' in globals():t4_cutoff.cancel()
t4_cutoff=threading.Timer(7200,release)
t4_cutoff.daemon=True
t4_cutoff.start()
print('Inputs OK, two-hour cutoff armed.',flush=True)
sp.run([sys.executable,'-m','pip','install','-q','ultralytics==8.4.226','lap==0.5.14'],check=True,timeout=350)
results=dst/'results'
results.mkdir(exist_ok=True)
log=results/'run.log'
with log.open('w') as f:
    p=sp.Popen([sys.executable,'-u','tracknight.py'],cwd=dst,stdout=f,stderr=sp.STDOUT)
    last=''
    while p.poll() is None:
        line=log.read_text(errors='replace').strip().splitlines()
        if line and last!=line[-1]:
            last=line[-1]
            print(last[:220],flush=True)
        if time.monotonic()-start>6600:
            p.kill();p.wait();break
        time.sleep(5)
ok=p.returncode==0 and (results/'DONE.json').exists()
if not ok:print(log.read_text(errors='replace')[-1800:])
name='/content/avd_tracks_t4_'+('complete' if ok else 'partial')
result=Path(shutil.make_archive(name,'zip',results))
with zipfile.ZipFile(result) as z:assert z.testzip() is None
print(result,checksum(result),result.stat().st_size,flush=True)
files.download(str(result))
