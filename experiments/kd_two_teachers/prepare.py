'''Build an isolated training overlay inside a fresh copy of the pinned archive.'''
from pathlib import Path
root=Path(__file__).resolve().parent
avd=root/'src'/'avd'
def change(file, a,b):
    p=avd/file
    s=p.read_text()
    if s.count(a)!=1: raise ValueError(a)
    p.write_text(s.replace(a,b))
change('training.py', '''teacher = load_teacher(self.teacher_path, self.device, self.kd.teacher_sha256)
                self.distiller = Distiller(model, teacher, self.kd, self.args.seed)''',
'''from avd.teachers import Teachers
                self.distiller = Teachers(self, model)''')
change('training.py','self.epoch_log.append(row)','''row["teachers"] = self.distiller.seen[self.epoch]
        if not all(__import__("math").isfinite(x) for x in [*row["loss"].values(), *row["kd_levels_last"], row["grad_norm_mean"], row["adapter_norm_mean"]]):
            raise FloatingPointError("nonfinite training")
        self.epoch_log.append(row)
        print("PROGRESS", self.distiller.mode, "epoch", row["epoch"], "teacher", row["teachers"], "sec", row["seconds"], flush=True)''')
change('kdrun.py','VARIANTS = selection.CANDIDATES','from avd.teachers import MODES as VARIANTS, HASHES')
change('kdrun.py','"trainset")]','"trainset", "teachers")]')
change('kdrun.py','"kd": plan.kd.as_dict()', '''"kd": {**{k:v for k,v in plan.kd.as_dict().items() if k!="teacher_sha256"}, "teachers":HASHES, "variants":list(VARIANTS),"split":"half","joint":"mean"}''')
change('kdrun.py','if variant not in VARIANTS:', 'if variant not in VARIANTS or not held_out or variant!=__import__("os").environ["KD_MODE"]:')
change('kdrun.py','plan.kd if variant == "kd" else None','plan.kd')
change('kdrun.py','''fresh = weights_digest(_clean_teacher(teacher, plan.kd, device))
        teacher_check = {"sha256": plan.kd.teacher_sha256, "unchanged": weights_digest(trainer.distiller.teacher) == fresh}''',
'''teacher_check = trainer.distiller.verify()''')
