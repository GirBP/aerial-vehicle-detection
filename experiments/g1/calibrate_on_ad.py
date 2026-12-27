import sys,os,json,torch
from pathlib import Path
torch.set_num_threads(5)
from avd.detector import check_budget,golden_frames
from avd.selection import score
from avd.common import TRAIN_CLIPS,sha256,ROOT
from ultralytics import YOLO
path=ROOT/'weights/g1.pt'
assert sha256(path)=='0ec6939deef4acf3293b2b62aad294683a85351b50a9cacba0ee73556cfdb367'
m=YOLO(str(path))
print(check_budget(m.model),m.names,flush=True)
frames={c:golden_frames(m,c,'cpu') for c in TRAIN_CLIPS}
s=score({0:frames})
print(s['conf'],s['mean_band_f1'],flush=True)
Path("test/g1_fit.json").write_text(json.dumps(dict(scores=s,frames=frames)))
