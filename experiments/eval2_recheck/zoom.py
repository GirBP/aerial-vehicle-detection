"""Doubtful ones large: the neighbourhood and the object itself, from the frame where it is biggest and, if there is one, from another second."""
from sheets import *
def zoom(reg, nums, path, size=240, per=18):
    out = []
    for q in range(0, len(nums), per):
        rows, row = [], []
        for num in nums[q:q + per]:
            t = reg[str(num)]; a = max(t, key=lambda x: (x[1][2] - x[1][0]) * (x[1][3] - x[1][1])); b = max(t, key=lambda x: abs(int(x[0][:5]) - int(a[0][:5])))
            row.append(np.hstack([crop(a[0], a[1], size, 7.0, 150), crop(a[0], a[1], size, 2.2, 40)])); cap = f"{num}   f{int(a[0][:5])} n{len(t)}"
            if b[0] != a[0]: row[-1][:size // 2, size + size // 2:] = crop(b[0], b[1], size // 2, 2.2, 40)
            bar = np.full((18, row[-1].shape[1], 3), 24, np.uint8); cv2.putText(bar, cap, (3, 14), 0, .5, (255, 255, 255), 1, cv2.LINE_AA); row[-1] = np.vstack([bar, row[-1]])
            row[-1] = np.hstack([row[-1], np.full((row[-1].shape[0], 8, 3), 24, np.uint8)])
            if len(row) == 3: rows.append(np.hstack(row)); row = []
        if row: r = np.hstack(row); rows.append(np.hstack([r, np.full((r.shape[0], rows[0].shape[1] - r.shape[1] if rows else 0, 3), 24, np.uint8)]))
        p = f"{path}_{len(out) + 1}.jpg"; cv2.imwrite(p, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92]); out.append(p)
    return out
if __name__ == "__main__":
    reg = json.loads((S / f"{sys.argv[1]}.json").read_text()); print(zoom(reg, [int(v) for v in sys.argv[2].split(",")], str(S / f"z_{sys.argv[1]}")))
