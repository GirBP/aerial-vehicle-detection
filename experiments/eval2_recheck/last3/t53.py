import sys; sys.path[:0]=['runs/scenes/work/recheck_eval2/last3','runs/scenes/work/recheck_eval2','runs/scenes/work/recheck_eval2/neon','runs/scenes/work/recheck_eval2/opus']
from common2 import *
from merge import iou, ios
st=review(); raw=load_json(ROOT/'data/labels_raw/eval2.json')
for n in ('00017.jpg','00021.jpg','00026.jpg'):
    r=raw[n]; B=[b['b'] for b in st[n]['boxes']]
    if n=='00017.jpg': b=r[53]; print('T53',[round(v) for v in b[:4]],'впевненість',round(b[4],2),'накриває:',[[round(v) for v in x] for x in B if ios(x,b[:4])>.5 or iou(x,b[:4])>.1])
