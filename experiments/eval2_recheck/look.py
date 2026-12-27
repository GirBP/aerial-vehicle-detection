from common2 import *
n, x0, y0, w, h, k = sys.argv[1], *map(int, sys.argv[2:6]), float(sys.argv[6])
im = img(n)[y0:y0 + h, x0:x0 + w]
im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
if len(sys.argv) > 8:
    for b in review()[n]["boxes"]:
        x1, y1, x2, y2 = [(v - o) * k for v, o in zip(b["b"], (x0, y0, x0, y0))]
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
cv2.imwrite(sys.argv[7], im, [cv2.IMWRITE_JPEG_QUALITY, 92])
print(im.shape)
