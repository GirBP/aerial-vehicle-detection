"""fix_big.py <list> <new list> <numbers of doubles> <numbers that are no vehicle at all>: only the oversized boxes of a track get the answer no."""
from big import *
from verdicts import add
if __name__ == "__main__":
    name, new, dbl, nov = sys.argv[1:5]; reg = json.loads((S / f"{name}.json").read_text()); F = pickle.load(open(S / "final.pkl", "rb")); excess(F)
    size = {(n, tuple(q["b"])): q["big"] for n in FR for q in F[n]}; out = {}
    for i in filter(None, dbl.split(",")): out[i] = [[n, b] for n, b in reg[i] if size[(n, tuple(b))] >= 1.4]
    for i in filter(None, nov.split(",")): out[i] = reg[i]
    (S / f"{new}.json").write_text(json.dumps(out)); add(new, "n"); print("boxes", sum(map(len, out.values())))
