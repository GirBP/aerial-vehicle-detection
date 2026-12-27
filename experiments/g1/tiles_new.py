"""Навчальні фрагменти 640x640 з розмічених знімків. tiles_new.py <вихід> <поріг прийняття> <поріг сумніву> <тека>=<розмітка.json>[!свій прийняття-сумніву][@масштаб:скільки,…] …

Для кожного масштабу беру зі знімка не більше ніж «скільки» фрагментів, найбагатших на машини; без позначки — усі в натуральному розмірі.

Клас 0 — машина, клас 1 — сумнівна зона, яку функція втрат пропускає (train_new.py). Мотоцикли (клас COCO 3) — це фон, бо розмітка людини їх не містить. Порожні фрагменти беру лише там, де вчитель не бачить нічого.
"""
import json, random, shutil, sys
from pathlib import Path
import cv2
SKIP = set(json.loads(Path(__file__).with_name("val_ids.json").read_text())) if Path(__file__).with_name("val_ids.json").exists() else set()  # перевірочні знімки в навчання не беру
OUT, ACC, DOUBT = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); T, EMPTY, VISIBLE = 640, 0.10, 0.4
random.seed(0); shutil.rmtree(OUT, ignore_errors=True)
for k in ("images", "labels"): (OUT / k / "train").mkdir(parents=True)
def starts(n):  # найменше фрагментів, що накривають сторону; єдиний фрагмент — у випадковому місці
    if n <= T: return [0]
    if n < 1.3 * T: return [random.randint(0, n - T)]
    k = -(-(n - 60) // (T - 60)); return [round(i * (n - T) / (k - 1)) for i in range(k)]
def cut(boxes, tx, ty, tw, th, acc):
    pos, ign = [], []
    for x1, y1, x2, y2, c, cl in boxes:
        a, b, p, q = max(x1, tx), max(y1, ty), min(x2, tx + tw), min(y2, ty + th)
        if p - a < 1 or q - b < 1: continue
        sure = c >= acc and (p - a) * (q - b) >= VISIBLE * (x2 - x1) * (y2 - y1)
        (pos if sure else ign).append((a - tx, b - ty, p - tx, q - ty))
    return pos, ign
def write(stem, im, pos, ign):
    h, w = im.shape[:2]; cv2.imwrite(str(OUT / "images/train" / f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (OUT / "labels/train" / f"{stem}.txt").write_text("\n".join(f"{c} {(a + p) / 2 / w:.6f} {(b + q) / 2 / h:.6f} {(p - a) / w:.6f} {(q - b) / h:.6f}" for c, L in ((0, pos), (1, ign)) for a, b, p, q in L))
if __name__ == "__main__":
    n = m = d = e = 0; sizes = []; empties = []
    for src in sys.argv[4:]:
        folder, lab = src.split("="); lab, _, sc = lab.partition("@"); lab, _, own = lab.partition("!"); acc, dbt = map(float, own.split("-")) if own else (ACC, DOUBT); L = json.loads(Path(lab).read_text()); tag = Path(folder).name[:2]
        scales = [(float(a), int(b)) for a, b in (x.split(":") for x in sc.split(","))] if sc else [(1.0, 10 ** 6)]
        for k in sorted(set(L) - SKIP):
            full = None
            for z, limit in scales:
                W, H = (round(v * z) for v in L[k]["size"]); boxes = [[v * z for v in b[:4]] + b[4:] for b in L[k]["boxes"] if b[4] >= dbt and b[5] != 3]
                if min(W, H) < 400: continue
                tw, th = min(T, W), min(T, H); cand = [(tx, ty, *cut(boxes, tx, ty, tw, th, acc)) for ty in starts(H) for tx in starts(W)]
                good = sorted((c for c in cand if c[2] and len(c[3]) <= 2 * len(c[2])), key=lambda c: -len(c[2]))[:limit]; void = [c for c in cand if not c[2] and not c[3]][:1]
                if not good and (not void or len(empties) >= 1500): continue
                if full is None: full = cv2.imread(f"{folder}/{k}.jpg")
                if full is None: break
                im = full if z == 1 else cv2.resize(full, (W, H), interpolation=cv2.INTER_AREA)
                for tx, ty, pos, ign in good:
                    write(f"{tag}{k}_{z:g}_{tx}_{ty}", im[ty:ty + th, tx:tx + tw], pos, ign); n += 1; m += len(pos); d += len(ign); sizes += [((p - a) * (q - b)) ** .5 for a, b, p, q in pos]
                for tx, ty, _, _ in void:
                    if len(empties) < 1500: empties.append((f"{tag}{k}_{z:g}_{tx}_{ty}", im[ty:ty + th, tx:tx + tw].copy()))
    random.shuffle(empties)
    for stem, im in empties[:int(EMPTY * n)]: write(stem, im, [], []); e += 1
    (OUT / "data.yaml").write_text(f"path: {OUT.resolve()}\ntrain: images/train\nval: images/train\nnames:\n  0: vehicle\n  1: doubt\n")
    sizes.sort(); q = lambda p: sizes[int(p * (len(sizes) - 1))]
    print(f"фрагментів {n} і {e} порожніх, машин {m}, сумнівних {d}; розмір машин, пікс.: 10 % {q(.1):.0f}, 50 % {q(.5):.0f}, 90 % {q(.9):.0f}")
