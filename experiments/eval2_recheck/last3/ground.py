"""Motion of the ground between neighbouring frames near 17, 21 and 26, kept in ground.pkl."""
import pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent / "opus"), str(HERE.parent), str(HERE.parent / "neon")]
import still
from still import FR, feats, ground
if __name__ == "__main__":
    t = time.time(); ks = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]; N = [f"{k:05d}.jpg" for k in ks]
    with ThreadPoolExecutor(6) as ex:
        still.F = dict(zip(N, ex.map(feats, N))); pairs = [(a, b) for a, b in zip(N, N[1:])] + [(b, a) for a, b in zip(N, N[1:])]; field = dict(zip(pairs, ex.map(lambda p: ground(*p), pairs)))
    pickle.dump(field, open(Path(__file__).parent / "ground.pkl", "wb")); print(len(field), min(len(v) for v in field.values()), round(time.time() - t), "s")
