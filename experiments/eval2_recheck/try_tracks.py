from fuse import *
import time
if __name__ == "__main__":
    t = time.time(); C = {n: candidates(n, {}) for n in FR}; T = tracks(C)
    print("candidates per frame", int(np.mean([len(c) for c in C.values()])), "tracks", len(T), "in", round(time.time() - t), "s")
    L = [len(t) for t in T]; print("track length: 1 frame", sum(x == 1 for x in L), "2-4", sum(2 <= x <= 4 for x in L), "5-13", sum(5 <= x <= 13 for x in L), "14+", sum(x >= 14 for x in L))
    A = [t for t in T if any(C[FR[k - 1]][i]["acc"] is not None for k, i in t)]
    print("tracks with an accepted box", len(A), "covering", sum(len(t) for t in A), "candidates, accepted among them", sum(C[FR[k - 1]][i]["acc"] is not None for t in A for k, i in t))
