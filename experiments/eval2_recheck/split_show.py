from split import *
import random
def picture(n, b, inner, size=150, ctx=2.6):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; side = max(56, ctx * max(b[2] - b[0], b[3] - b[1])); k = size / side
    im = cv2.warpAffine(img(n), np.array([[k, 0, size / 2 - k * cx], [0, k, size / 2 - k * cy]], np.float32), (size, size), flags=cv2.INTER_CUBIC); out = im.copy()
    t = lambda q: [int(round(v)) for v in (k * (q[0] - cx) + size / 2, k * (q[1] - cy) + size / 2, k * (q[2] - cx) + size / 2, k * (q[3] - cy) + size / 2)]
    x = t(b); cv2.rectangle(out, (x[0], x[1]), (x[2], x[3]), (0, 255, 255), 1)
    for q in inner: x = t(q); cv2.rectangle(out, (x[0], x[1]), (x[2], x[3]), (0, 255, 0), 1)
    return np.hstack([im, out])
if __name__ == "__main__":
    F = pickle.load(open(S / "final.pkl", "rb")); local(F); todo = []
    for n in FR:
        for q in F[n]:
            t = two_cars(n, q)
            if t: todo.append((n, q["b"], t, round(float(q["r"]), 1)))
    random.seed(5); p = random.sample(todo, 40); rows = []
    for i in range(0, 40, 5): rows.append(np.hstack([np.hstack([picture(*x[:3]), np.zeros((150, 6, 3), np.uint8)]) for x in p[i:i + 5]]))
    cv2.imwrite(str(S / "split.jpg"), np.vstack([np.vstack([r, np.zeros((6, r.shape[1], 3), np.uint8)]) for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 92]); print(len(todo), [x[3] for x in p])
