"""Epoch-2 (steady state) summary of every run in res/."""
import glob, json, os, statistics as st, sys

B = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(f"{B}/res2/*.json")):
    R = json.load(open(f)); n = os.path.basename(f)[:-5]
    e2 = [s for s in R["steps"] if s["e"] == 2]
    row = dict(run=n, bs_end=(R["steps"] or [{}])[-1].get("bs"), amp=R.get("amp_active"), live_gb=round(max([s["live"] for s in R["steps"]] or [0]) / 2**30, 2), loss=[round(sum(x.values()), 2) for x in R.get("loss", [])], aborted=R.get("aborted"), error=R.get("error"))
    allsteps = R["steps"]
    if allsteps:
        row["drv_peak_gb"] = round(max(s["drv"] for s in allsteps) / 2**30, 2)
        row["cur_peak_gb"] = round(max(s["cur"] for s in allsteps) / 2**30, 2)
        row["tree_rss_gb"] = round(max(s["tree"]["rss"] for s in allsteps) / 2**30, 2)
    if len(e2) >= 3:
        t0 = R["epoch_start"][1]["t"]; t1 = e2[-1]["t"]; T = t1 - t0
        dts = sorted(s["dt"] for s in e2[:-1])  # last batch is partial
        a, b = R["epoch_start"][1]["tree"], e2[-1]["tree"]
        cpu_u, cpu_s = b["user"] - a["user"], b["sys"] - a["sys"]
        va = R["epoch_start"][1]["vm"]; vb = next((s["vm"] for s in reversed(e2) if s["vm"]), None) or R["end"]["vm"]
        d = lambda k: vb.get(k, 0) - va.get(k, 0)
        smp = [s for s in R["samples"] if t0 <= s["t"] <= t1]
        row.update(img_s=round(412 / T, 1), epoch_s=round(T, 1), step_p50=round(st.median(dts), 2),
                   step_max=round(max(dts), 2), jitter=round(max(dts) / st.median(dts), 2),
                   proc_sys_share=round(cpu_s / max(cpu_u + cpu_s, 1e-9), 2), cpu_util=round((cpu_u + cpu_s) / T, 2),
                   vcs_s=round((b["vcs"] - a["vcs"]) / T), pfaults_s=round((b["pfaults"] - a["pfaults"]) / T),
                   compress_s=round(d("Compressions") / T), decompress_s=round(d("Decompressions") / T),
                   swapouts=d("Swapouts"), swapins=d("Swapins"), pageouts=d("Pageouts"),
                   sys_pct=round(st.mean(s["sys"] for s in smp), 1) if smp else None,
                   swap_delta_gb=round((smp[-1]["swap"] - R["base"]["swap"]) / 2**30, 2) if smp else None,
                   pressure_max=max(s["pressure"] for s in smp) if smp else None)
    rows.append(row)
json.dump(rows, open(f"{B}/summary2.json", "w"), indent=1)
keys = ["run", "bs_end", "amp", "live_gb", "loss", "img_s", "epoch_s", "step_p50", "step_max", "jitter", "drv_peak_gb", "cur_peak_gb", "tree_rss_gb", "proc_sys_share",
        "cpu_util", "sys_pct", "vcs_s", "pfaults_s", "compress_s", "decompress_s", "swapouts", "swapins", "swap_delta_gb", "pressure_max", "aborted", "error"]
print("\t".join(keys))
for r in rows:
    print("\t".join(str(r.get(k, "")) for k in keys))
