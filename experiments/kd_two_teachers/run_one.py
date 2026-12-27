import os, sys
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from avd.kdrun import Plan, train_one
from avd.teachers import MODES
mode,clip,out,models=sys.argv[1:]
assert mode in MODES and clip in list("ABCD")
os.environ["KD_MODE"]=mode
trial=os.environ.get("KD_TRIAL")=="1"
if trial:
    import torch
    torch.set_num_threads(4)
plan=Plan(epochs=2,smoke=True,imgsz=96,batch=2,nbs=2,fraction=.01) if trial else Plan()
train_one(mode,clip,0,plan,Path(out),root/'jobs',Path(models),'cpu' if trial else '0',0 if trial else 4)
