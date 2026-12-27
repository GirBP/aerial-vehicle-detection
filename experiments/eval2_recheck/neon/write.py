"""The result as src/recheck.py reads it: boxes of every frame (numbers of the boxes that stay), the 34 cards as they were and the new ones with pictures."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from common2 import *
from sheets import crop
D = json.load(open(HERE / "final_set2.json")); st = review(); folder = ROOT / "data/review/decide_eval2"; cards = load_json(folder / "items.json")["items"]
NOTES = {"Q1": ("Темний предмет біля краю білого навісу: авто чи темний отвір навісу", None), "Q3": ("Білий предмет із гострим носом біля жовтого будинку: пікап чи човен на причепі", None), "Q4": ("Яскраво-зелений предмет між деревами: авто чи контейнер", None),
         "Q5": ("Довга смуга біля жовтого будинку: світлий верх, темний бік. Схоже на бетонний заїзд", "no"), "Q6": ("Така сама смуга біля сусіднього будинку. Схоже на бетонний заїзд", "no"), "Q7": ("Сірий короб біля дороги: будка чи кузов вантажівки", None)}
frames = {}
for n in FR:
    now = [b["b"] for b in st[n]["boxes"]]; L = []
    for b in D["out"][n]:
        if b["how"] == "person": continue
        i = next((i for i, x in enumerate(now) if max(abs(p - q) for p, q in zip(x, b["b"])) <= .06), None); q = now[i] if i is not None else [round(float(max(0, min(v, m))), 1) for v, m in zip(b["b"], (3840, 2160, 3840, 2160))]
        if q[2] - q[0] >= 4 and q[3] - q[1] >= 4: L.append({"b": q, "acc": i, "how": b["how"], "voices": b["voices"]})
    frames[n] = L
whole = {"00010.jpg": [2437.0, 1733.0, 2583.0, 1806.0], "00016.jpg": [2127.0, 1838.0, 2280.0, 1896.0]}; asked = []
for q in cards: asked.append({**q, "boxes": [[f, whole.get(f, b) if q["n"] == 2 else b] for f, b in q["boxes"]]})
for f, b in whole.items(): frames[f] = [x for x in frames[f] if x["b"] != b]      # the card brings this box itself
H = 300; sep = np.zeros((H, 5, 3), np.uint8); area = lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1])
for k, (q, (note, advice)) in enumerate(NOTES.items()):
    bs = sorted([f, [round(float(v), 1) for v in b]] for f, b in D["ask"][q]); n = 35 + k; asked.append({"n": n, "note": note, "advice": advice, "boxes": bs})
    b1 = max(bs, key=area); far = max(bs, key=lambda x: abs(int(x[0][:5]) - int(b1[0][:5]))); cv2.imwrite(str(folder / f"{n}.jpg"), np.hstack([crop(b1[0], b1[1], H, 9.0, 190), sep, crop(b1[0], b1[1], H, 2.4, 44), sep, np.vstack([crop(far[0], far[1], 150, 2.4, 44), crop(far[0], far[1], 150, 6.0, 120)])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
json.dump({"frames": frames, "questions": asked}, open(HERE / "look2.json", "w"), ensure_ascii=False); import collections
print("boxes", sum(map(len, frames.values())), "stay", sum(b["acc"] is not None for f in frames.values() for b in f), "new", sum(b["acc"] is None for f in frames.values() for b in f), dict(collections.Counter(b["how"] for f in frames.values() for b in f))); print([(q["n"], len(q["boxes"]), q["note"]) for q in asked[34:]])
