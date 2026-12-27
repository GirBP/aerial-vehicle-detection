"""Whole-run view (all epochs) of second-round runs: python inspect_runs.py <run name> ..."""
import collections, json, os, statistics as st, sys
D = os.path.dirname(os.path.abspath(__file__))
for n in sys.argv[1:]:
    R = json.load(open(f"{D}/res2/{n}.json")); a, b, S = R["base"]["vm"], R["end"]["vm"], R["samples"]
    ep = [x["t"] for x in R["epoch_start"]]
    last = [s["t"] for s in R["steps"]][-1]
    print(n, "| error", (R.get("error") or "-")[:90], "| aborted", R["aborted"], "| batch", sorted({s["bs"] for s in R["steps"]}))
    print("  power", R["power"], "->", R["power_end"].split("\t")[-1].strip())
    print("  epoch s", [round(y - x, 1) for x, y in zip(ep, ep[1:] + [last])])
    d = [s["dt"] for s in R["steps"] if s["e"] > 1 and s["bs"] == R["steps"][-1]["bs"]]; m = st.median(d)
    in_run = [s for s in S if ep[1] <= s["t"] <= last]; T = last - ep[1]
    va, vb = R["epoch_start"][1]["vm"], R["epoch_start"][-1]["vm"]; Tv = ep[-1] - ep[1]
    print(f"  from epoch 2: step p50 {m:.2f} max/med {max(d) / m:.2f} share>1.5x {sum(x > 1.5 * m for x in d) / len(d):.4f}"
          f" | sys {st.mean(s['sys'] for s in in_run):.1f}% | compress/s {(vb['Compressions'] - va['Compressions']) / max(Tv, 1):.0f}"
          f" | pressure {dict(collections.Counter(s['pressure'] for s in in_run))} thermal {dict(collections.Counter(s.get('thermal') for s in in_run))}")
    print(f"  swapouts whole run {b['Swapouts'] - a['Swapouts']} | driver max {max(s['drv'] for s in R['steps']) / 2**30:.2f} GB"
          f" live {max(s['live'] for s in R['steps']) / 2**30:.2f} GB | loss {[round(v, 2) for v in R['loss'][-1].values()]}")
