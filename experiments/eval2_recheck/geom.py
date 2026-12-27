"""Which box sits best on the car? IoU with the human box on clip A, 200-400 m, before and after the editor's tightening to the body."""
from common2 import *
from avd.common import LABELS
from snap import tighten_boxes
gt = load_json(LABELS / "A.json")
src = {"yolo x2": "cal_yolo26x_pt_2_1280.json", "rtdetr x2": "cal_rtdetr-x_pt_2_640.json", "rtdetr x1": "cal_rtdetr-x_pt_1_640.json", "owl x2": "cal_owlv2-base_2_960.json"}
for name, f in src.items():
    D = json.loads((S / f).read_text()); raw, tight, sh = [], [], []
    for key, P in D.items():
        n = key.split("/")[1]; im = cv2.imread(str(FRAMES / key)); v = view_of("A", n)
        G = [g[:4] for g, d in zip(gt[n], distances([g[:4] for g in gt[n]], v)) if 200 <= d < 400]; P = [p[:4] for p in P if p[4] >= .15]
        if not G or not P: continue
        m = iou_matrix(np.array(P, float), np.array(G, float)); pairs = [(int(m[:, j].argmax()), j) for j in range(len(G)) if m[:, j].max() > .3]
        t = tighten_boxes(im, [P[i] for i, _ in pairs])
        for (i, j), (b, ok) in zip(pairs, t):
            raw.append(m[i, j]); tight.append(iou_matrix(np.array([b], float), np.array([G[j]], float))[0, 0])
            p, g = P[i], G[j]; sh.append([(g[0] - p[0]) / (g[2] - g[0]), (g[1] - p[1]) / (g[3] - g[1]), (p[2] - g[2]) / (g[2] - g[0]), (p[3] - g[3]) / (g[3] - g[1])])
    print(f"{name:10} pairs {len(raw):3} | raw: median IoU {np.median(raw):.2f}, below 0.5: {np.mean(np.array(raw) < .5):.0%} | tightened: {np.median(tight):.2f}, below 0.5: {np.mean(np.array(tight) < .5):.0%} | too wide by, left top right bottom:", np.round(np.median(sh, 0), 2))
