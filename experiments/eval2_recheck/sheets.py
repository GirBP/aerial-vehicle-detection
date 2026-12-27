"""Contact sheets: every track is a strip of up to three pictures from different seconds, with corner marks around the box and a number. No votes are shown."""
from common2 import *
CELL = 150

def crop(n, b, size=CELL, ctx=2.7, least=56):
    im = img(n); cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; side = max(least, ctx * max(b[2] - b[0], b[3] - b[1])); k = size / side
    M = np.array([[k, 0, size / 2 - k * cx], [0, k, size / 2 - k * cy]], np.float32)
    out = cv2.warpAffine(im, M, (size, size), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA, borderValue=(40, 40, 40))
    x1, y1, x2, y2 = [int(round(v)) for v in (k * (b[0] - cx) + size / 2 - 2, k * (b[1] - cy) + size / 2 - 2, k * (b[2] - cx) + size / 2 + 2, k * (b[3] - cy) + size / 2 + 2)]
    t = max(5, int(0.22 * min(x2 - x1, y2 - y1)))
    for (x, y), (dx, dy) in zip(((x1, y1), (x2, y1), (x1, y2), (x2, y2)), ((1, 1), (-1, 1), (1, -1), (-1, -1))):
        for a, b2 in (((x, y), (x + dx * t, y)), ((x, y), (x, y + dy * t))): cv2.line(out, a, b2, (0, 255, 255), 1)
    return out

def pick(track, C, most=3):
    """Frames of a track to show: the largest picture and others far from it in time."""
    area = lambda t: (lambda b: (b[2] - b[0]) * (b[3] - b[1]))(C[FR[t[0] - 1]][t[1]]["b"])
    if len(track) <= most: return track
    s = sorted(track); return [s[0], max(s[len(s) // 4: -len(s) // 4 or None] or s, key=area), s[-1]] if most == 3 else [max(s, key=area)]

def sheet(items, path, width=1548, most=3, size=CELL):
    """items: [(number, [(frame, box), ...])]; crops of one track stand side by side."""
    rows, x, row = [], 0, []
    for num, crops in items:
        w = len(crops) * (size + 2) + 8
        if x + w > width: rows.append(row); row, x = [], 0
        row.append((x, num, crops)); x += w
    rows.append(row); H = size + 20; out = np.full((len(rows) * H, width, 3), 24, np.uint8)
    for r, row in enumerate(rows):
        for x, num, crops in row:
            cv2.putText(out, str(num), (x + 3, r * H + 15), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
            for i, (n, b) in enumerate(crops):
                out[r * H + 19:r * H + 19 + size, x + i * (size + 2):x + i * (size + 2) + size] = crop(n, b, size)
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 92]); return out.shape
