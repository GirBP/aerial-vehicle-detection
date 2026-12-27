"""Pictures of the places in frames 17, 21 and 26 that no Opus reader has seen, drawn from the boxes that stand now. As before, four errors per frame are
planted in the pictures only; the key stays in key.json and is not looked at before answers.json is written."""
import collections, json, random, shutil, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
import make
from make import *
HERE = Path(__file__).parent; OUT = Path("scratch/last3"); make.PW = 990; FRAMES3 = ("00017.jpg", "00021.jpg", "00026.jpg")
def read_windows():
    key = json.load(open(HERE.parent / "opus/key.json")); win = collections.defaultdict(list)
    for g in range(1, 10):
        for f in json.load(open(HERE.parent / f"opus/answers/{g}.json")):
            if f.startswith("w"): win[key[f"{g}/{f}"]["frame"]].append(key[f"{g}/{f}"]["core"])
    return win
if __name__ == "__main__":
    if (HERE / "key.json").exists(): raise SystemExit("the key exists: a new one would not fit the pictures already read")
    st, win, rng, key = review(), read_windows(), random.SystemRandom(), {}; shutil.rmtree(OUT, ignore_errors=True); OUT.mkdir(parents=True)
    for n in FRAMES3:
        B = [b["b"] for b in st[n]["boxes"]]; z = distances(B, view_of("eval2", n)); near = [b for b, v in zip(B, z) if v < 400]; far = [b for b, v in zip(B, z) if v >= 400]
        was = lambda b: any(w[0] <= c_(b)[0] < w[2] and w[1] <= c_(b)[1] < w[3] for w in win[n]); todo, done = [b for b in near if not was(b)], [b for b in near if was(b)]
        bad, used = plant(n, todo, B, rng); show = [(b, None) for i, b in enumerate(todo) if i not in used] + [(e["box"], e["kind"]) for e in bad if "box" in e]; rng.shuffle(show); numbered = [(i + 1, b) for i, (b, _) in enumerate(show)]; k = 0
        for r in cover([b for b, _ in show] + [e["at"] for e in bad if "at" in e]):
            k += 1; f = f"f{n[3:5]}_{k:02d}.jpg"; geo = picture(n, r, numbered, far + done, OUT / f); key[f] = {"frame": n, "core": r, "geo": geo}
        key[n] = {"boxes": {i: b for i, b in numbered}, "planted": [{**e, "n": next((i for i, b in numbered if b == e.get("box")), None)} for e in bad]}; print(n, "boxes to read", len(todo), "windows", k)
    json.dump(key, open(HERE / "key.json", "w"))
