"""ready.pkl -> result.json: the boxes of every frame and the questions, with one picture per question."""
from disputed import *
from sheets import crop
def fuse_name(s): return {"yolo": "yolo26x", "rtde": "rtdetr-x", "owl1": "owlv2", "owl2": "owlv2", "haik": "haiku"}[s[:4]]

if __name__ == "__main__":
    F, Q, G = pickle.load(open(S / "ready.pkl", "rb")); old = review()
    for i in (0, 14):                                                    # the white van, wrongly taken for two cars
        for k, (b, d) in G[i]["m"].items():
            n = FR[k - 1]; j = next(j for j, o in enumerate(old[n]["boxes"]) if o["b"] == b); F[n] = [q for q in F[n] if iou_matrix(np.array([b], float), np.array([q["b"]], float))[0, 0] < .45]; F[n].append({"b": b, "t": -3, "acc": j, "v": {}, "how": "seen", "d": d})
    P = pickle.load(open(S / "removed.pkl", "rb"))                       # accepted boxes that would disappear, by place
    for i in (5, 10, 11):                                                # the van once more, a car behind a pole, a parked car: they stay
        for k, b in P[i - 1]["m"].items(): F[FR[k - 1]].append({"b": b, "t": -4, "acc": next(j for j, o in enumerate(old[FR[k - 1]]["boxes"]) if o["b"] == b), "v": {}, "how": "hand", "d": 0})
    P[2]["m"].update(P[11]["m"])                                         # the load on the trailer, two places of one thing
    for i, note, advice in ((1, "Рекламний щит уздовж дороги", "no"), (3, "Вантаж на причепі. Сам пікап має свою рамку", "no"), (4, "Біла пляма за деревами, стоїть на місці", "no"), (7, "Паркан або кущ біля будинку", "no"),
                            (9, "Червоний дах сараю", "no"), (13, "Червоне світлове табло, машини за ним не видно", "no"), (14, "Плафони ліхтаря", "no"), (2, "Червоний предмет на краю кадру: вантажівка чи сарай", None), (8, "Пляма в глибокій тіні: авто?", None)):
        Q.append({"note": note, "advice": advice, "boxes": [[FR[k - 1], P[i - 1]["m"][k]] for k in sorted(P[i - 1]["m"])]})
    # near repeats among the seen boxes: two outlines of one vehicle
    rep = 0
    for n in FR:
        rank = lambda q: (q["how"] == "hand" or bool(q.get("whole")), q["acc"] is not None, len({s[:4] for s in q["v"]}), max((c for c, _ in q["v"].values()), default=0)); keep = []
        for q in sorted(F[n], key=rank, reverse=True):
            if any((x := iou_matrix(np.array([q["b"]], float), np.array([z["b"]], float))[0, 0]) >= .45 or (x >= .3 and ios(q["b"], z["b"]) >= .62) or ios(q["b"], z["b"]) >= .8 for z in keep): rep += 1; continue
            keep.append(q)
        F[n] = keep
    W, H = 760, 300; (S / "cards").mkdir(exist_ok=True)
    for i, q in enumerate(Q, 1):
        q["n"] = i; bs = q["boxes"]; big = max(bs, key=lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1])); far = max(bs, key=lambda x: abs(int(x[0][:5]) - int(big[0][:5])))
        a = crop(big[0], big[1], H, 9.0, 190); b = crop(big[0], big[1], H, 2.4, 44); c = crop(far[0], far[1], 150, 2.4, 44); e = crop(far[0], far[1], 150, 6.0, 120)
        cv2.imwrite(str(S / "cards" / f"{i}.jpg"), np.hstack([a, np.zeros((H, 5, 3), np.uint8), b, np.zeros((H, 5, 3), np.uint8), np.vstack([c, e])]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    out = {"frames": {n: [{"b": [round(float(v), 1) for v in q["b"]], "acc": q["acc"], "how": q["how"], "voices": sorted({fuse_name(s) for s in q["v"]}) } for q in F[n]] for n in FR},
           "questions": [{"n": q["n"], "note": q["note"], "advice": q["advice"], "boxes": [[f, [round(float(v), 1) for v in b]] for f, b in q["boxes"]]} for q in Q]}
    (S / "result.json").write_text(json.dumps(out)); d = np.concatenate([distances([q["b"] for q in F[n]], view_of("eval2", n)) for n in FR]); how = [q["how"] for n in FR for q in F[n]]
    print("repeats", rep, "| boxes", len(d), {h: how.count(h) for h in sorted(set(how))}, "| 0-200", int((d < 200).sum()), "| 200-400", int(((d >= 200) & (d < 400)).sum()), "| beyond", int((d >= 400).sum()))
    kept = sum(q["acc"] is not None for n in FR for q in F[n]); print("of the 4559 accepted boxes kept", kept, "| questions", len(Q), "covering boxes", sum(len(q["boxes"]) for q in Q))
