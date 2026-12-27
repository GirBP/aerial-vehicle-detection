"""Second round of bench_one.py: also measures live MPS memory inside the step, real AMP and OOM recovery.

One training configuration, 2 epochs, with per-step timing and OS-level pressure counters.

Usage: python bench_one.py '<json cfg>' <out.json>
cfg keys (extra: force_amp bypasses check_amp, which always returns False on MPS): cfg, batch, workers, empty (none|step|epoch), amp, cache, deterministic, epochs, guard_swap_gb
"""
import json, os, resource, subprocess, sys, threading, time

import psutil
import torch
from ultralytics import YOLO

ROOT = "."
me = psutil.Process()


def pressure_level():
    try:
        return int(subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout)
    except Exception:
        return -1


def vmstat():
    d = {}
    for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines()[1:]:
        k, _, v = line.partition(":")
        try:
            d[k.strip().strip('"')] = int(v.strip().rstrip("."))
        except ValueError:
            pass
    return d


def proc_tree():
    ps = [me] + me.children(recursive=True)
    rss = ut = st = vcs = ivcs = pf = pin = 0
    for p in ps:
        try:
            m = p.memory_info(); t = p.cpu_times(); c = p.num_ctx_switches()
            rss += m.rss; ut += t.user + t.children_user; st += t.system + t.children_system
            vcs += c.voluntary; ivcs += c.involuntary; pf += getattr(m, "pfaults", 0); pin += getattr(m, "pageins", 0)
        except psutil.Error:
            pass
    return dict(rss=rss, user=ut, sys=st, vcs=vcs, ivcs=ivcs, pfaults=pf, pageins=pin, nproc=len(ps))


if __name__ == "__main__":
    C = json.loads(sys.argv[1]); OUT = sys.argv[2]
    R = dict(power=subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.split("'")[1], cfg=C, steps=[], samples=[], aborted=None)
    base_swap = psutil.swap_memory().used
    R["base"] = dict(swap=base_swap, avail=psutil.virtual_memory().available, vm=vmstat(), pressure=pressure_level())
    stop = False


    def dump():
        with open(OUT, "w") as f:
            json.dump(R, f)


    def sampler():
        psutil.cpu_times_percent(None)
        while not stop:
            time.sleep(1.0)
            ct = psutil.cpu_times_percent(None); sw = psutil.swap_memory(); vm = psutil.virtual_memory()
            s = dict(t=time.time(), sys=ct.system, user=ct.user, idle=ct.idle, swap=sw.used, sin=sw.sin, sout=sw.sout,
                     avail=vm.available, pressure=pressure_level(),
                     thermal=int(subprocess.run(["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], capture_output=True, text=True).stdout.split()[-1]))
            R["samples"].append(s)
            crit = sum(1 for x in R["samples"][-5:] if x["pressure"] >= 4)
            if (sw.used - base_swap) / 2**30 > C.get("guard_swap_gb", 2.5) or crit >= 5:
                R["aborted"] = f"guard: swap +{(sw.used - base_swap) / 2**30:.2f} GB, pressure {s['pressure']}"
                R["end"] = dict(vm=vmstat(), tree=proc_tree(), t=time.time())
                dump()
                for p in me.children(recursive=True):
                    p.kill()
                os._exit(3)


    threading.Thread(target=sampler, daemon=True).start()
    state = dict(epoch=0, t_last=None)


    def on_epoch_start(tr):
        state["epoch"] += 1
        state["t_last"] = time.time()
        R.setdefault("epoch_start", []).append(dict(t=time.time(), tree=proc_tree(), vm=vmstat()))
        if C.get("empty") == "epoch":
            torch.mps.empty_cache()


    def on_batch_end(tr):
        if C.get("empty") == "step":
            torch.mps.empty_cache()
        now = time.time()
        R["steps"].append(dict(live=state.pop("live", 0), drv_fwd=state.pop("drv_fwd", 0), bs=tr.train_loader.batch_size, e=state["epoch"], dt=now - state["t_last"], t=now,
                               drv=torch.mps.driver_allocated_memory(), cur=torch.mps.current_allocated_memory(),
                               rss=me.memory_info().rss, tree=proc_tree(), vm=vmstat() if len(R['steps'])%5==0 else None))
        state["t_last"] = time.time()


    if C.get("force_amp"):
        import ultralytics.engine.trainer as T
        T.check_amp = lambda m: True


    def probe(module, inp, out):
        # training forward returns the loss; everything kept for backward is allocated at this point
        if module.training and isinstance(inp[0], dict):
            state["live"] = torch.mps.current_allocated_memory()
            state["drv_fwd"] = torch.mps.driver_allocated_memory()


    def on_train_start(tr):
        tr.model.register_forward_hook(probe)
        R["amp_active"] = bool(tr.amp)


    model = YOLO(f"{ROOT}/configs/{C['cfg']}.yaml")
    model.add_callback("on_train_epoch_start", on_epoch_start)
    # Ultralytics 8.4 forces workers=0 on MPS in BaseTrainer.__init__; the loaders are built after this callback
    model.add_callback("on_pretrain_routine_start", lambda tr: setattr(tr.args, "workers", C.get("workers", 0)))
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_end", lambda tr: R.setdefault("loss", []).append(
        {k: float(v) for k, v in tr.tloss.items()} if isinstance(tr.tloss, dict) else [float(x) for x in tr.tloss]))
    t0 = time.time()
    R["start"] = dict(t=t0, tree=proc_tree(), vm=vmstat())
    try:
        model.train(data=f"{ROOT}/data/yolo_holdout/data.yaml", imgsz=640, epochs=C.get("epochs", 2), batch=C["batch"], device="mps",
                    project="scratch/bench/runs", name=os.path.basename(OUT)[:-5], exist_ok=True,
                    pretrained=False, seed=0, workers=C.get("workers", 4), scale=0.5, mosaic=1.0, close_mosaic=0, fliplr=0.5,
                    flipud=0.5, degrees=0.0, amp=C.get("amp", False), cache=C.get("cache", False),
                    deterministic=C.get("deterministic", True), patience=0, plots=False, val=False, verbose=False)
    except Exception as e:  # noqa: BLE001
        R["error"] = repr(e)[:500]
    R["end"] = dict(vm=vmstat(), tree=proc_tree(), t=time.time(), self_rusage=list(resource.getrusage(resource.RUSAGE_SELF)))
    R["power_end"] = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    stop = True
    dump()
