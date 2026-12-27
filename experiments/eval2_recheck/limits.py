"""The row of every frame above which the ground is farther than 520 m: height of the camera from the accepted boxes, median over the frame."""
from common2 import *
from avd.distance import focal_px
lim, rows = {}, []
for n in FR:
    v = view_of("eval2", n); f = focal_px(v); B = [b["b"] for b in review()[n]["boxes"]]; d = distances(B, v)
    cy = np.array([(b[1] + b[3]) / 2 for b in B]); down = np.radians(np.clip(v.tilt + np.degrees(np.arctan((cy - v.height / 2) / f)), 1, 90))
    h = float(np.median(d * np.sin(down)))
    y = np.arange(0, 2160); dd = np.radians(np.clip(v.tilt + np.degrees(np.arctan((y - v.height / 2) / f)), .5, 90)); far = h / np.sin(dd)
    row = int(y[far <= 520][0]) if (far <= 520).any() else 0
    lim[f"eval2/{n}"] = row; rows.append((int(n[:5]), round(v.tilt, 1), round(h), row, int(far[0]), int(far[-1]), int(min(cy[d < 450])) if (d < 450).any() else None))
json.dump(lim, open(S / "limits.json", "w"))
print("frame, tilt, camera height m, first row nearer than 520 m, distance at the top, at the bottom, topmost accepted box < 450 m")
for r in rows[::4] + [rows[-1]]: print(r)
