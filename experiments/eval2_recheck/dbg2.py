from fuse import *
import pickle
if __name__ == "__main__":
    n, (x, y) = "00001.jpg", (3258, 291); hit = lambda b: b[0] <= x <= b[2] and b[1] <= y <= b[3] and b[2] - b[0] < 90
    for k, f in FILES.items():
        D = json.loads((S / f).read_text())[f"eval2/{n}"]; print(k, "all", len(D), "here", [b for b in D if hit(b)][:4])
    print("clusters", [(q["b"], q["conf"], q["votes"]) for q in clusters(n) if hit(q["b"])][:3])
    for p in ("tracks_1.pkl", "tracks.pkl"):
        C, T, A = pickle.load(open(S / p, "rb")); print(p, [(o["b"], {a: b[0] for a, b in o["v"].items()}, o["d"]) for o in C[n] if hit(o["b"])][:3])
    new = {k: json.loads((S / f).read_text()) for k, f in FILES.items()}; C = candidates(n, new); print("now", [(o["b"], {a: b[0] for a, b in o["v"].items()}, o["d"]) for o in C if hit(o["b"])][:3])
    near = [o for o in C if abs((o["b"][0] + o["b"][2]) / 2 - x) < 60 and abs((o["b"][1] + o["b"][3]) / 2 - y) < 50]; print("neighbours", [([round(v) for v in o["b"]], sorted(o["v"])) for o in near][:12])
