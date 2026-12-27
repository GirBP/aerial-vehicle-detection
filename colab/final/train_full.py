"""Fresh process. Imports are restricted to the extracted A–D training package."""
from pathlib import Path
import sys, os, json, math, shutil, time
base=Path.cwd().resolve()
sys.path.insert(0,str(base/'src'))
from avd.kdrun import train_one, Plan, problems_of, protocol, check_versions
from avd.common import TRAIN_CLIPS, EVAL_CLIPS, load_json, sha256, digest, ROOT
from avd.trainset import check_fold
from avd.training import PairTrainer
import torch
mode=sys.argv[1]
if mode not in ('control','m_then_x') or base!=ROOT:
    raise ValueError('Unexpected run')
if any((base/'data'/k/c).exists() or (base/'data'/k/(c+'.json')).exists() for k in ['frames','labels','tracks'] for c in EVAL_CLIPS):
    raise ValueError('Test data in training workspace')
check_versions()
# The runner never enables this hook in Colab. Local miniature tests are kept outside the results.
mini=sys.argv[2:]==['--local-smoke']
if mini:
    torch.set_num_threads(4)
    plan=Plan(epochs=2,batch=2,smoke=True,imgsz=96,nbs=2,fraction=.01)
else:
    if sys.argv[2:] or not torch.cuda.is_available(): raise ValueError('GPU required')
    plan=Plan()
os.environ['KD_MODE']=mode
original=PairTrainer.close_epoch
def progress(self):
    original(self)
    row=self.epoch_log[-1]
    vals=[*row['loss'].values(),*row.get('kd_levels_last',[]),row['grad_norm_mean']]
    if not all(map(math.isfinite,vals)):raise FloatingPointError('nonfinite loss')
    n=row['epoch']
    remain=(plan.epochs-n)*sum(t['seconds'] for t in self.epoch_log[-4:])/len(self.epoch_log[-4:])/60
    print(f"AVD | {mode} | {n:02d}/{plan.epochs} | {row.get('teachers','baseline')} | {row['seconds']:.1f} s | ETA ~{remain:.1f} min",flush=True)
PairTrainer.close_epoch=progress
folder=train_one(mode,'',0,plan,base/'local',base/'jobs',base/'models','cpu' if mini else '0',0 if mini else 4)
problems=problems_of(folder,digest(protocol(plan)))
if problems: raise RuntimeError(problems)
print('AVD | Committed',folder.name,flush=True)
