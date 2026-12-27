"""Автор, назва, посилання й ліцензія кожного завантаженого знімка Open Images. Читає файли опису набору з мережі рядок за рядком."""
import csv, io, sys, urllib.request
from pathlib import Path
from collections import Counter
have = {f.stem for f in Path("img").glob("*.jpg")}; rows = {}
for u in ("https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv", "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv", "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv"):
    with urllib.request.urlopen(u, timeout=60) as r:
        for d in csv.DictReader(io.TextIOWrapper(r, "utf-8", newline="")):
            if d["ImageID"] in have: rows[d["ImageID"]] = [d["ImageID"], d["Author"], d["Title"], d["OriginalLandingURL"], d["License"]]
    print(u.split("/")[-1], len(rows), flush=True)
with open("attribution.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["image_id", "author", "title", "source", "license"]); w.writerows(rows[k] for k in sorted(rows))
print("знімків", len(have), "з автором", len(rows), Counter(r[4] for r in rows.values()))
