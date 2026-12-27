"""Відбір знімків Open Images: вид згори чи з дрона і поруч дорога, місто або машини. pick.py <вихід.json> < рядки CSV"""
import json, sys
AIR = {"/m/01w5c_": "aerial", "/m/08863x": "birdview", "/m/02qt53h": "birdseye"}
CTX = {"/m/0k4j": "car", "/m/012f08": "motorveh", "/m/01prls": "landveh", "/m/07r04": "truck", "/m/01bjv": "bus", "/m/07yv9": "vehicle", "/m/0dv5r": "vehicle2", "/m/06gfj": "road", "/m/0cz_0": "highway", "/m/0335j": "freeway", "/m/014mpm": "intersection",
       "/m/09x3lm": "junction", "/m/033j3c": "lane", "/m/01c8br": "street", "/m/02500f": "overpass", "/m/02jxn5": "parkinglot", "/m/01jp76": "parking", "/m/0j_s4": "metro", "/m/02nfxt": "residential", "/m/034z7h": "cityscape", "/m/01n32": "city",
       "/m/017kvv": "infra", "/m/0204fg": "skyline", "/m/0bjyj5": "traffic", "/m/01qnl_": "thoroughfare", "/m/056mk": "metropolis", "/m/039jbq": "urban area", "/m/02fzs": "downtown", "/m/09qqq": "wall", "/m/0btp2": "traffic2", "/m/02mhj": "ecosystem"}
cur, lab, out, n = None, {}, {}, 0
def flush():
    a = {AIR[k]: v for k, v in lab.items() if k in AIR}
    if a and max(a.values()) >= 0.5: out[cur] = {**a, **{CTX[k]: v for k, v in lab.items() if k in CTX}}
for line in sys.stdin:
    p = line.rstrip("\n").split(",")
    if len(p) != 4 or p[0] == "ImageID": continue
    if p[0] != cur:
        if cur: flush(); n += 1
        cur, lab = p[0], {}
    if p[2] in AIR or p[2] in CTX: lab[p[2]] = max(lab.get(p[2], 0), round(float(p[3]), 2))
if cur: flush(); n += 1
json.dump(out, open(sys.argv[1], "w")); print("переглянув", n, "знімків, відібрав", len(out))
