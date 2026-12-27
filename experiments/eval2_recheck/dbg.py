from final import *
from fuse import fams
if __name__ == "__main__":
    C, T, A, J = load(); V = judge(C, T, J); of = {(q, i): j for j, t in enumerate(T) for q, i in t}
    n, pts = "00001.jpg", {"red car": (665, 355), "dark red": (680, 592), "dark below it": (668, 645), "white": (500, 285), "black right": (930, 375), "two cars": (1050, 465), "yellow truck": (710, 255), "dark": (780, 545)}
    for name, (px, py) in pts.items():
        x, y = 3050 + px / 3.2, 180 + py / 3.2; print(name, (round(x), round(y)))
        for i, o in enumerate(C[n]):
            b = o["b"]
            if b[0] <= x <= b[2] and b[1] <= y <= b[3] and (b[2] - b[0]) < 90:
                t = of[(1, i)]; f = {k: round(v, 2) for k, v in fams(o["v"]).items()}
                print("   ", [round(v) for v in b], f, "me", o.get("me"), o.get("ref"), "| track", V[t], A[t]["kind"], "len", A[t]["len"], "d", o["d"])
