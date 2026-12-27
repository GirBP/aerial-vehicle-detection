"""My answers on the undecided objects go in; what stays open and which accepted boxes I would remove -> questions.pkl, and the boxes -> ready.pkl"""
from disputed import *
YES = [15, 32, 36, 37, 39, 45, 49, 60, 62, 66, 70, 72, 73, 75, 76, 79, 83, 90, 91, 97, 99, 101]
ASK = {3: "Білий причіп або фургон між будинками", 5: "Білий кузов за деревом і жовтою вивіскою", 9: "Темний предмет біля будинку", 10: "Білі видовжені предмети біля рожевого будинку: човни, причепи чи навіс",
       11: "Житлові причепи біля паркану", 13: "Сірий предмет на узбіччі рампи", 17: "Предмет біля будинку, частково за пальмою", 18: "Авто біля будинків, погано видно", 20: "Темні авто або тінь під естакадою",
       26: "Темний предмет біля жовтого будинку", 30: "Темна пляма біля стовпа на дорозі", 31: "Коричневий предмет у парку", 33: "Білий предмет перед ґанком: авто чи човен під чохлом", 42: "Темне авто або паркан біля будинку",
       47: "Припарковане авто біля будинку", 51: "Сірий предмет під естакадою", 53: "Білі авто за деревами в парку", 54: "Білі авто за деревами в парку", 55: "Темний предмет із білою плямою на стежці", 71: "Помаранчевий кузов між будинками: шкільний автобус?",
       78: "Авто за гілками на рампі", 87: "Ряд авто за гілками", 88: "Авто на узбіччі біля рампи", 100: "Авто, наполовину сховане за огорожею"}
if __name__ == "__main__":
    F = pickle.load(open(S / "last2.pkl", "rb")); obj = pickle.load(open(S / "objects.pkl", "rb")); old = review(); H = grounds(); added = 0
    def room(n, b): return not F[n] or (iou_matrix(np.array([b], float), np.array([q["b"] for q in F[n]], float)).max() < .35 and all(ios(b, q["b"]) < .6 for q in F[n]))
    for i in YES:
        for k, b, d, o in obj[i - 1]["m"]:
            if room(FR[k - 1], b): F[FR[k - 1]].append({"b": b, "t": -2, "acc": o["acc"], "v": o["v"], "how": "seen", "d": d}); added += 1
    Q = []
    for i, note in ASK.items():
        m = {}
        for k, b, d, o in obj[i - 1]["m"]:
            if room(FR[k - 1], b) and (k not in m or support(o) > support(m[k][2])): m[k] = (b, d, o)
        if m: Q.append({"note": note, "advice": None, "boxes": [[FR[k - 1], m[k][0]] for k in sorted(m)]})
    # boxes that were accepted and have no partner now
    lost = []
    for n in FR:
        B = np.array([q["b"] for q in F[n]], float); asked = [b for q in Q for f, b in q["boxes"] if f == n]
        for b in old[n]["boxes"]:
            if iou_matrix(np.array([b["b"]], float), B).max() >= .45: continue
            if asked and iou_matrix(np.array([b["b"]], float), np.array(asked, float)).max() >= .45: continue
            lost.append((int(n[:5]), b["b"], round(float(distances([b["b"]], view_of("eval2", n))[0]))))
    pt = lambda k, b: cv2.perspectiveTransform(np.array([[[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]]], np.float32), H[k])[0, 0]; G = []
    for k, b, d in lost:
        p = pt(k, b); s = max(b[2] - b[0], b[3] - b[1])
        for g in G:
            if np.linalg.norm(g["p"] - p) < .7 * max(s, g["s"]) + 5 and k not in g["m"]: g["m"][k] = (b, d); break
        else: G.append({"p": p, "s": s, "m": {k: (b, d)}})
    pickle.dump((F, Q, G), open(S / "ready.pkl", "wb")); d = np.array([q["d"] for n in FR for q in F[n]])
    print("added", added, "| all", len(d), "| 0-200", int((d < 200).sum()), "| 200-400", int(((d >= 200) & (d < 400)).sum()), "| questions", len(Q), "boxes", sum(len(q["boxes"]) for q in Q))
    print("accepted boxes that I would remove:", len(lost), "nearer than 400 m:", sum(x[2] < 400 for x in lost), "places", len(G), "sizes", sorted((len(g["m"]) for g in G), reverse=True)[:30])
    from sheets import sheet
    G.sort(key=lambda g: -len(g["m"])); mid = lambda g: sorted(g["m"])[len(g["m"]) // 2]
    sheet([(i + 1, [(FR[mid(g) - 1], g["m"][mid(g)][0])]) for i, g in enumerate(G)], S / "lost.jpg", 1548, 1, 118); pickle.dump((F, Q, G), open(S / "ready.pkl", "wb"))
