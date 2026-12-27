"""Оцінка «без одного запису»: для кожного запису A-D беру ваги, які його не бачили, і рахую показники разом на 24 золотих кадрах.
eval_lovo.py <ваги для A> <ваги для B> <ваги для C> <ваги для D> [вихід.json]"""
import json, sys
from pathlib import Path
A = sys.argv; H = Path(__file__).resolve().parent; WS = dict(zip("ABCD", A[1:5])); sys.argv = ["sizes.py", A[1], "ABCD", "480,960,1920,3200"]
__file__ = str(H / "sizes.py"); exec((H / "sizes.py").read_text().split('if __name__ == "__main__":')[0])
FR = []
for c in CL:
    m = YOLO(WS[c]); L = load_json(LABELS / f"{c}.json")
    for n in sorted(load_json(GOLDEN)[c]):
        img = read_image(FRAMES / c / n); k = WORK_LONG / max(img.shape[:2]); FR.append((c, [[v * k for v in b[:4]] for b in L[n]], view_of(c, n, k), {s: predict(m, img, s) for s in SZ}))
def fuse(P, S, R, iou=0.4):
    if len(S) == 1: return P[S[0]]
    out = []
    for s in S:
        p = P[s]; a = ((p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1])).sqrt() * (s / WORK_LONG); out.append(p[((a >= R[0]) | (s == max(S))) & ((a <= R[1]) | (s == min(S)))])
    q = torch.cat(out); return q[nms(q[:, :4], q[:, 4], iou)]
out = {}
for name, S, R in (("1920", (1920,), None), ("4 розміри", (480, 960, 1920, 3200), (10, 80))):
    fr = [(c, {"gt": g, "pred": fuse(P, S, R).tolist(), "view": v}) for c, g, v, P in FR]; res, ap = sweep([f for _, f in fr]); t = max(res, key=lambda t: f1(res[t])); r = res[t]
    out[name] = dict(ap=round(ap, 4), f1=round(f1(r), 4), conf=t, bands={b: [round(r[b]["detection_rate"], 3), round(r[b]["precision"], 3)] for b in r if b != "_meta"}, clips={c: round(sweep([f for k, f in fr if k == c])[1], 4) for c in CL})
    print("LOVO", name, json.dumps(out[name], ensure_ascii=False), flush=True)
if len(A) > 5: Path(A[5]).write_text(json.dumps(out, ensure_ascii=False))
