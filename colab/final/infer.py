"""Predict a local image or video using the released single-class checkpoint."""
import argparse,sys,json
from pathlib import Path
import cv2
from ultralytics import YOLO
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from avd.common import load_json,sha256
from avd.detector import Inference,predict_frame,check_budget
from avd.tracks import video_frames
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('--out',type=Path,default=Path('detections.jsonl'))
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    d=load_json(root/'results/final/decision.json')
    weights=root/d['weights']
    if sha256(weights)!=d['weights_sha256']:raise ValueError('Weights changed')
    model=YOLO(str(weights));check_budget(model.model)
    cfg=Inference(**d['inference'])
    image=cv2.imread(str(a.input))
    frames=[(0,image)] if image is not None else video_frames(a.input)
    with a.out.open('x') as f:
        for i,img in frames:
            boxes,s=predict_frame(model,img,a.device,cfg)
            keep=[[*[v/s for v in b[:4]],b[4]] for b in boxes if b[4]>=d['conf']]
            print(json.dumps({'frame':i,'vehicle_xyxy_conf':keep}),file=f)
    print(a.out)
