"""My verdicts, kept by box, not by number: they survive a new numbering. verdicts.json: [{"v": y/n/u/g, "why", "boxes": [[frame, box], ...]}]"""
from common2 import *
P = S / "verdicts.json"
def add(name, default, **groups):
    """groups: n="1,2", u="3" ...; every other number of the list <name>.json gets the default."""
    reg = json.loads((S / f"{name}.json").read_text()); D = json.loads(P.read_text()) if P.exists() else []
    D = [d for d in D if d["list"] != name]; what = {int(i): k for k, s in groups.items() for i in s.split(",") if i.strip()}
    unknown = set(what) - {int(i) for i in reg}
    if unknown: raise SystemExit(f"no such numbers: {unknown}")
    D += [{"list": name, "num": int(i), "v": what.get(int(i), default), "boxes": b} for i, b in reg.items() if what.get(int(i), default) != "-"]
    P.write_text(json.dumps(D)); import collections; print(name, collections.Counter(d["v"] for d in D if d["list"] == name), "| all", len(D))
