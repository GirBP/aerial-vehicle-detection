"""The paired series `control` / `kd` on a GPU (see avd/kdrun.py). The notebook kd_colab.ipynb calls these steps one after another.

  kd_train.py check    --out DIR   files of the package, versions, GPU; a short real training of both variants on every fold: finite losses, equal
                                   batches, a teacher that does not change, time and memory of full steps
  kd_train.py run      --out DIR   the trainings one after another; complete ones are recognised by their files and skipped
  kd_train.py pack     --out DIR   checks every run again and makes the archive kd_partall_<series>.zip
  kd_train.py choose   --out DIR   the rule of avd/selection.py, written down before the trainings, gives selection.json; nobody types a choice in
  kd_train.py final    --out DIR   the winner on all four clips; reads DIR/<series>/selection.json
  kd_train.py collect  --out DIR   everything to take home in one file, avd_kd_results_<series>.zip

Everything lies in DIR/<series>, for example full-a6feda3e0b07: the kind of the series and the beginning of its protocol id. So a trial, a full
series and a series of a later version of the code can share one DIR, and none of them can replace a run or an archive of another.

--part 1 (held out A, B) and --part 2 (C, D) split the check, the runs and the archive between two machines; then merge_kd.py joins the two
archives at home, and final gets its selection.json. --without-kd leaves only the control, so that the work can be finished even if the distillation
fails its check. --smoke is a trial of the machinery in a few minutes: its results can never be merged with real ones.
"""
import argparse
import json
import shutil
import signal
import statistics as st
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from avd.archive import Refused, same_content, write_zip
from avd.common import ROOT, digest, load_json, save_json, sha256
from avd.kdrun import FILES, PARTS, SMOKE, VARIANTS, Plan, check_versions, environment, problems_of, protocol, run_id, train_one
from avd.merging import join

JOBS = ROOT / "jobs"
TEACHER_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt"


def plan_of(a) -> Plan:
    return SMOKE if a.smoke else Plan()


def series(a) -> Path:
    """The folder of this series: its kind and its protocol."""
    plan = plan_of(a)
    return a.out / f"{'smoke' if plan.smoke else 'full'}-{digest(protocol(plan))[:12]}"


def jobs_of(a) -> list[tuple[str, str, int]]:
    """Fold by fold, the two variants of a fold next to each other: an interrupted session leaves complete pairs."""
    return [(v, c, s) for s in a.seeds for c in PARTS[a.part] for v in (VARIANTS[:1] if a.without_kd else VARIANTS)]


def unfinished(a) -> list[tuple[str, str, int]]:
    """The jobs that have no complete run of this protocol yet."""
    home, pid = series(a), digest(protocol(plan_of(a)))
    return [j for j in jobs_of(a) if problems_of(home / "runs" / run_id(*j), pid)]


def refuse_another_machine(a, env: dict):
    """A series that was begun goes on with the same GPU and versions. Asked first, so that no hour is spent where the series cannot be finished."""
    left = unfinished(a)
    for j in jobs_of(a):
        if j not in left and (was := load_json(series(a) / "runs" / run_id(*j) / "record.json")["environment"]) != env:
            raise SystemExit(f"{run_id(*j)} was made with {was}, now it is {env}. Pairs must share one kind of GPU: choose the same runtime type, or another --out")


def check_package():
    """The unpacked files against the list that was made when the package was built."""
    f = ROOT / "MANIFEST.json"
    if not f.is_file():
        return print("no MANIFEST.json: running from the project folder, not from a package")
    m = load_json(f)
    bad = [p for p, h in m["files"].items() if not (ROOT / p).is_file() or sha256(ROOT / p) != h]
    if bad:
        raise SystemExit(f"{len(bad)} files of the package are missing or damaged: {bad[:5]}. Unpack the archive again.")
    print(f"package: {len(m['files'])} files, all hashes agree, built {m['built']}")


def get_teacher(a) -> Path:
    """The public weights of YOLO26x; the hash is checked before the file is ever opened."""
    from avd.distill import TEACHER_SHA256
    path = Path(a.teacher).resolve() if a.teacher else ROOT / "models" / "yolo26x.pt"  # a training starts in another folder than the driver
    if a.without_kd:
        return path
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {TEACHER_URL}", flush=True)
        import torch
        torch.hub.download_url_to_file(TEACHER_URL, str(path), progress=False)
    if sha256(path) != TEACHER_SHA256:
        raise SystemExit(f"{path} is not the published yolo26x.pt: delete it and start again")
    return path


def stop_children_on_sigterm():
    """The notebook stops the driver with SIGTERM. Turned into an exception, it lets child() end the training on the GPU first."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def check_folder(a) -> Path:
    """One per part: two notebooks may share a folder on Google Drive."""
    return series(a) / f"check_part{a.part}"


def child(a, *args, log: Path) -> int:
    """One training in a process of its own, so that its GPU memory is free afterwards. The output goes to the log file."""
    cmd = [sys.executable, __file__, *args, "--out", str(a.out), "--device", a.device, "--workers", str(a.workers), "--teacher", str(a.teacher)]
    cmd += ["--smoke"] * a.smoke + ["--without-kd"] * a.without_kd + (["--part", a.part] if getattr(a, "part", None) else [])
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            t = time.time()
            while p.poll() is None:
                time.sleep(2)
                if time.time() - t > 60:
                    t = time.time()
                    print(f"      {last_epoch(log)}", flush=True)
        finally:  # the cell was stopped: no training may stay on the GPU
            if p.poll() is None:
                p.terminate()
                p.wait()
    return p.returncode


def last_epoch(log: Path) -> str:
    rows = [r for r in log.read_text(errors="replace").replace("\r", "\n").splitlines() if "/" in r[:14] and r[:12].strip()[:1].isdigit()]
    return "epoch " + rows[-1].split()[0] if rows else "starting"


def tail(log: Path, n: int = 1800) -> str:
    return log.read_text(errors="replace").replace("\r", "\n")[-n:]


# ---- check

def check(a):
    import torch
    check_versions()
    check_package()
    env = environment(a.device)
    print("environment:", json.dumps(env))
    if a.device.isdigit() and not torch.cuda.is_available():
        raise SystemExit("no GPU: Runtime -> Change runtime type -> L4 GPU, then run all cells again")
    if not unfinished(a):
        return print("every training of this series is complete, there is nothing to check")
    refuse_another_machine(a, env)
    plan, folder = plan_of(a), check_folder(a)
    if passed_check(a, env):
        return print("this check has already passed with the same package and the same GPU")
    a.teacher = str(get_teacher(a))
    shutil.rmtree(folder, ignore_errors=True)
    result = {"protocol_id": digest(protocol(plan)), "environment": env, "part": a.part, "folds": {}, "passed": False, "problems": []}
    save_json(result, folder / "check.json")
    for c in PARTS[a.part]:
        file, log = folder / f"no{c}.json", folder / f"no{c}.log"
        print(f"fold without {c}: two short trainings on its real tiles ...", flush=True)
        if child(a, "check-one", "--held-out", c, log=log) or not file.is_file():
            result["problems"].append(f"fold without {c}: the check stopped")
            print(tail(log))
            continue
        r = load_json(file)
        result["folds"][c] = r
        result["problems"] += [f"fold without {c}: {p}" for p in r["problems"]]
        print("   " + "; ".join(f"{v}: {x['seconds_per_epoch']:.1f} s per epoch, peak memory {x['peak_gb'] or 'not measured'} GB" for v, x in r["variants"].items()))
    result["passed"] = not result["problems"]
    save_json(result, folder / "check.json")
    if not result["passed"]:
        raise SystemExit("THE CHECK FAILED, nothing long was started. Details are in " + str(folder) + "\n  " + "\n  ".join(result["problems"]))
    print("CHECK PASSED. " + forecast(a, [{v: x["seconds_per_epoch"] for v, x in r["variants"].items()} for r in result["folds"].values()]))


def forecast(a, seconds: list[dict[str, float]]) -> str:
    """From the seconds per epoch of every fold. The final training reads four clips instead of three; until the choice, the slower variant counts."""
    epochs = plan_of(a).epochs
    text = f"The {len(jobs_of(a))} trainings will take about {sum(sum(s.values()) for s in seconds) * epochs * len(a.seeds) / 60:.0f} min"
    if a.part == "all":
        text += f", the final one up to {max(st.mean(s[v] for s in seconds) for v in seconds[0]) * 4 / 3 * epochs / 60:.0f} min more"
    return text + ", plus 1-2 min of preparation for each."


def passed_check(a, env: dict) -> bool:
    """A check counts only for the same protocol, machine, folds and variants."""
    f = check_folder(a) / "check.json"
    r = load_json(f) if f.is_file() else {}
    want = VARIANTS[:1] if a.without_kd else VARIANTS
    return bool(r.get("passed") and r["protocol_id"] == digest(protocol(plan_of(a))) and r["environment"] == env
                and all(c in r["folds"] and set(want) <= set(r["folds"][c]["variants"]) for c in PARTS[a.part]))


def check_one(a):
    """Child process: both variants for two epochs (the last one without mosaic) on one fold, with full backward steps."""
    import torch

    from avd.kdrun import fold_for
    from avd.training import train, weights_digest
    plan, c = plan_of(a), a.held_out
    fold, info = fold_for(c, JOBS)
    out, problems, seen = {}, [], {}
    for v in VARIANTS[:1] if a.without_kd else VARIANTS:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        start = {}

        def remember(trainer, start=start):
            if trainer.distiller:
                start.update(teacher=weights_digest(trainer.distiller.teacher), adapters=weights_digest(trainer.distiller.adapters))
        from avd import training
        make = training.PairTrainer.__init__

        def with_memory(self, *x, make=make, remember=remember, **k):
            make(self, *x, **k)
            self.add_callback("on_train_start", remember)
        training.PairTrainer.__init__ = with_memory
        try:
            last, t = train(fold / "data.yaml", JOBS / f"check_{v}_no{c}", plan.kd if v == "kd" else None, a.teacher, epochs=2, batch=plan.batch, seed=0,
                            device=a.device, workers=a.workers, **plan.overrides())
        finally:
            training.PairTrainer.__init__ = make
        peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else None
        total = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else None
        numbers = [x for r in t.epoch_log for x in [*r["loss"].values(), r["grad_norm_max"], *r.get("kd_levels_last", []), r.get("adapter_norm_mean", 0.0)]]
        if not all(x == x and abs(x) != float("inf") for x in numbers):
            problems.append(f"{v}: a loss or a gradient is not finite")
        if peak and peak > 0.93 * total:
            problems.append(f"{v}: {peak:.1f} of {total:.1f} GB of GPU memory are taken, too close to the limit")
        if t.distiller:
            if weights_digest(t.distiller.teacher) != start["teacher"]:
                problems.append("the teacher changed")
            if weights_digest(t.distiller.adapters) == start["adapters"]:
                problems.append("the adapters did not learn")
        seen[v] = {"initial": t.initial_weights, "batches": t.audit.epochs, "final": sha_of_weights(last)}
        out[v] = {"seconds_per_epoch": max(r["seconds"] for r in t.epoch_log), "peak_gb": None if peak is None else round(peak, 2), "epochs": t.epoch_log}
        t.distiller = t.model = None
    if len(seen) == 2:
        x, y = seen["control"], seen["kd"]
        problems += [f"the variants differ in {what}" for what, k in (("their initial weights", "initial"), ("their training batches", "batches")) if x[k] != y[k]]
        if x["final"] == y["final"]:
            problems.append("the term does not reach the student: both variants have the same weights")
    save_json({"fold": info, "variants": out, "fingerprints": seen, "problems": problems}, check_folder(a) / f"no{c}.json")


def sha_of_weights(path: Path) -> str:
    from ultralytics import YOLO

    from avd.training import weights_digest
    return weights_digest(YOLO(str(path)).model)


# ---- run

def run(a):
    plan, env, home = plan_of(a), environment(a.device), series(a)
    pid = digest(protocol(plan))
    if unfinished(a):
        refuse_another_machine(a, env)
        if not passed_check(a, env):
            raise SystemExit("run the check first (kd_train.py check): there is no passed check of this part with this package and this GPU")
        a.teacher = str(get_teacher(a))
    print(f"results: {home}", flush=True)
    failed = []
    for v, c, s in jobs_of(a):
        name = run_id(v, c, s)
        if not problems_of(home / "runs" / name, pid):
            print(f"{name}: complete, skipped", flush=True)
            continue
        print(f"{name}: training {plan.epochs} epochs ...", flush=True)
        t, log = time.time(), home / "logs" / f"{name}.log"
        code = child(a, "one", "--variant", v, "--held-out", c, "--seeds", str(s), log=log)
        wrong = problems_of(home / "runs" / name, pid)  # the files decide, not the exit code alone
        if code or wrong:
            failed.append(name)
            print(f"{name}: FAILED (exit code {code}): {wrong}\n{tail(log)}", flush=True)
        else:
            print(f"{name}: complete and checked, {(time.time() - t) / 60:.1f} min", flush=True)
    if failed:
        raise SystemExit(f"not finished: {failed}. Run the cell again: complete trainings are kept.")
    print(f"ALL {len(jobs_of(a))} TRAININGS{'' if a.part == 'all' else f' OF PART {a.part}'} ARE COMPLETE")


def one(a):
    """Child process: one training. A finished run stays, of whatever protocol it is; only the rest of an interrupted one is replaced."""
    home = series(a)
    target = home / "runs" / run_id(a.variant, a.held_out, a.seeds[0])
    if not problems_of(target):
        raise SystemExit(f"{target} holds a complete run, it is never replaced")
    train_one(a.variant, a.held_out, a.seeds[0], plan_of(a), home, JOBS / home.name, Path(a.teacher), a.device, a.workers)


# ---- results

def keep_or_write(path: Path, files: dict[str, Path], about: dict) -> Path:
    """An archive with the same content stays as it is: its hash is part of the choice, and a second start must not change it."""
    return path if same_content(path, files) else write_zip(path, files, {**about, "made": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


def part_archive(a) -> Path:
    home, content = series(a), ("_control-only" if a.without_kd else "") + ("" if a.seeds == [0] else "_seeds" + "-".join(map(str, sorted(a.seeds))))
    return home / f"kd_part{a.part}{content}_{home.name}.zip"


def pack(a):
    pid, home = digest(protocol(plan_of(a))), series(a)
    names = [run_id(*j) for j in jobs_of(a)]
    wrong = [p for n in names for p in problems_of(home / "runs" / n, pid)]
    if wrong:
        raise SystemExit("not packed:\n  " + "\n  ".join(wrong))
    files = {f"runs/{n}/{f}": home / "runs" / n / f for n in names for f in [*FILES, "record.json"]}
    files |= {f"logs/{n}.log": home / "logs" / f"{n}.log" for n in names if (home / "logs" / f"{n}.log").is_file()}
    files |= {f"check/{p.name}": p for p in sorted(check_folder(a).glob("*.json"))}
    z = keep_or_write(part_archive(a), files, {"part": a.part, "protocol_id": pid, "runs": names})
    print(f"{z}: {len(names)} runs, {z.stat().st_size / 1e6:.1f} MB, sha256 {sha256(z)}")


def choose(a):
    """The choice by the rule of avd/selection.py, from the archive and only once. It decides which variant the final training takes."""
    home, archive = series(a), part_archive(a)
    if a.part != "all":
        raise SystemExit("the choice needs all four folds: join the archives of the two parts at home with merge_kd.py")
    if not archive.is_file():
        raise SystemExit(f"there is no {archive}: run the step pack first")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            print(join([archive], Path(tmp), not a.without_kd, trial=a.smoke))
        except Refused as e:
            raise SystemExit(f"REFUSED: {e}") from None
        f, new = home / "selection.json", load_json(Path(tmp) / "selection.json")
        if f.exists() and load_json(f) != new:
            raise SystemExit(f"{f} says something else than these runs do: the choice is made once. The runs and their archive are kept")
        for name in ("summary.md", "selection.json"):
            if not (home / name).exists():
                shutil.copy(Path(tmp) / name, home / f"{name}.part")
                (home / f"{name}.part").replace(home / name)


def final(a):
    """The winner on all four clips. The choice is read from selection.json and cannot be typed in here."""
    plan, home = plan_of(a), series(a)
    a.selection = Path(a.selection) if a.selection else home / "selection.json"
    if not a.selection.is_file():
        raise SystemExit(f"selection.json is needed in {home}: the step choose makes it. For a series split between two machines take it from merge_kd.py")
    s, pid = load_json(a.selection), digest(protocol(plan))
    if s.get("protocol_id") != pid:
        raise SystemExit("selection.json was made under another protocol than this package")
    check_versions()
    check_package()
    a.without_kd, name = s["winner"] == "control", run_id(s["winner"], "", 0)
    if problems_of(home / "runs" / name, pid):
        a.teacher = str(get_teacher(a))
        print(f"{name}: {s['winner']} on A, B, C and D, {plan.epochs} epochs, seed 0 ...", flush=True)
        log = home / "logs" / f"{name}.log"
        code = child(a, "one", "--variant", s["winner"], "--held-out", "", "--seeds", "0", log=log)
        wrong = problems_of(home / "runs" / name, pid)
        if code or wrong:
            raise SystemExit(f"{name}: FAILED (exit code {code}): {wrong}\n{tail(log)}")
    files = {f"runs/{name}/{f}": home / "runs" / name / f for f in [*FILES, "record.json"]} | {"selection.json": a.selection}
    z = keep_or_write(final_archive(home, s), files, {"part": "final", "protocol_id": pid, "runs": [name]})
    print(f"{z}: the final detector, {z.stat().st_size / 1e6:.1f} MB, sha256 {sha256(z)}")


def final_archive(home: Path, selection: dict) -> Path:
    return home / f"kd_final_{selection['winner']}_{home.name}.zip"


def collect(a):
    """One file to take home: the runs, the choice and, if it has been trained, the final detector."""
    home = series(a)
    last = final_archive(home, load_json(home / "selection.json"))
    parts = [part_archive(a), *([last] if last.is_file() else []), home / "selection.json", home / "summary.md"]
    if missing := [str(p) for p in parts if not p.is_file()]:
        raise SystemExit(f"nothing was collected, these files are missing: {missing}")
    z = keep_or_write(home / f"avd_kd_results_{home.name}.zip", {p.name: p for p in parts}, {"part": "results", "protocol_id": digest(protocol(plan_of(a)))})
    print(f"{z}: {', '.join(p.name for p in parts)}; {z.stat().st_size / 1e6:.1f} MB, sha256 {sha256(z)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"check": check, "run": run, "pack": pack, "choose": choose, "final": final, "collect": collect, "one": one, "check-one": check_one}
    ap.add_argument("what", choices=list(steps))
    ap.add_argument("--part", choices=list(PARTS), default="all")
    ap.add_argument("--out", type=Path, required=True, help="folder that outlives the session, e.g. on Google Drive")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--without-kd", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--teacher", default="", help="yolo26x.pt; downloaded from the Ultralytics release when absent")
    ap.add_argument("--selection", help="default: selection.json in the folder of the series")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    ap.add_argument("--held-out", default="", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.out = a.out.resolve()
    stop_children_on_sigterm()
    steps[a.what](a)


if __name__ == "__main__":
    main()
