"""Відкриті державні ортофото 10 см/піксель: випадкові ділянки 300x300 м навколо міст і розв'язок. ortho_fetch.py <тека> [точок на місце]

Кожен знімок записано в manifest.json із джерелом і ліцензією. Випадковість задано зерном, тож набір той самий на будь-якій машині.
"""
import json, math, random, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
UA = {"User-Agent": "generic-media-client/1.0 (python-urllib)"}
SRC = {"NL": ("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0", "Actueel_orthoHR", "Beeldmateriaal.nl / PDOK, CC BY 4.0"),
       "DE": ("https://www.wms.nrw.de/geobasis/wms_nw_dop", "nw_dop_rgb", "Geobasis NRW, dl-de/zero-2-0"),
       "CH": ("https://wms.geo.admin.ch/", "ch.swisstopo.swissimage", "swisstopo, open government data"),
       "CZ": ("https://ags.cuzk.gov.cz/arcgis1/services/ORTOFOTO/MapServer/WMSServer", "0", "CUZK, CC BY 4.0")}
PLACES = {"NL": [(5.1214,52.0907),(4.9041,52.3676),(4.4777,51.9244),(4.3007,52.0705),(5.4697,51.4416),(6.5665,53.2194),(5.0913,51.5555),(5.2647,52.3508),(4.7683,51.5719),(5.8528,51.8126),
                 (5.8987,51.9851),(6.0830,52.5168),(5.6910,50.8514),(5.7999,53.2012),(6.8937,52.2215),(4.6462,52.3874),(5.0560,52.0640),(4.3810,52.0590),(4.5900,51.8700),(5.4500,52.1720),(5.1440,52.0600),(4.8400,52.3360),(4.7800,52.3300),(5.9560,51.9960)],
          "DE": [(6.9603,50.9375),(6.7735,51.2277),(7.4653,51.5136),(7.0116,51.4556),(6.7623,51.4344),(7.2162,51.4818),(7.1508,51.2562),(8.5325,52.0302),(7.0982,50.7374),(7.6261,51.9607),(6.0839,50.7753),(6.4428,51.1805),
                 (7.0857,51.5177),(6.5853,51.3388),(6.8600,51.3650),(7.0500,50.9480),(7.0000,51.0450),(6.8080,51.4420),(7.5200,51.4200)],
          "CH": [(8.5417,47.3769),(6.1432,46.2044),(7.5886,47.5596),(7.4474,46.9480),(6.6323,46.5197),(8.7241,47.4988),(8.3093,47.0502),(9.3767,47.4245),(8.9511,46.0037),(7.2474,47.1368)],
          "CZ": [(14.4378,50.0755),(16.6068,49.1951),(18.2625,49.8209),(13.3776,49.7384),(15.0562,50.7671),(17.2509,49.5938),(14.4747,48.9747),(15.8328,50.2092),(15.7790,50.0343),(17.6707,49.2265)]}
GSD, RADIUS_M = 0.10, 2200
SIDES = {"NL": 2500}  # більший знімок цей сервіс відхиляє
def job(a):
    name, cc, lon, lat = a; base, layer, lic = SRC[cc]
    x, y = lon * 20037508.34 / 180, math.log(math.tan((90 + lat) * math.pi / 360)) * 20037508.34 / math.pi
    side = SIDES.get(cc, 3000); half = GSD * side / 2 / math.cos(math.radians(lat))
    p = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS=layer, STYLES="", CRS="EPSG:3857", BBOX=f"{x-half},{y-half},{x+half},{y+half}", WIDTH=side, HEIGHT=side, FORMAT="image/jpeg")
    f = OUT / f"{name}.jpg"
    for k in range(3):
        try:
            if not f.exists():
                with urllib.request.urlopen(urllib.request.Request(base + "?" + urllib.parse.urlencode(p), headers=UA), timeout=60) as r:
                    b = r.read(); assert "image" in r.headers.get("Content-Type", ""), b[:150]
                f.write_bytes(b)
            return dict(name=name, source=cc, lon=lon, lat=lat, gsd=GSD, license=lic, kb=f.stat().st_size // 1024)
        except Exception as e: err = e; time.sleep(2 * (k + 1))
    return dict(name=name, source=cc, error=str(err)[:160])
OUT, PER = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3
OUT.mkdir(parents=True, exist_ok=True); rnd = random.Random(0); jobs = []
for cc, pts in PLACES.items():
    for i, (lon, lat) in enumerate(pts):
        for j in range(PER):
            r, t = RADIUS_M * math.sqrt(rnd.random()), rnd.random() * 2 * math.pi
            jobs.append((f"{cc}{i:02d}_{j}", cc, round(lon + r * math.cos(t) / 111320 / math.cos(math.radians(lat)), 6), round(lat + r * math.sin(t) / 111320, 6)))
rnd.shuffle(jobs); t = time.time()
with ThreadPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
json.dump(res, open(OUT / "manifest.json", "w"), indent=0); bad = [r for r in res if "error" in r]
print(f"знімків {len(res) - len(bad)}, помилок {len(bad)}, {sum(r.get('kb', 0) for r in res) // 1024} МБ, {time.time() - t:.0f} с", bad[:3])
