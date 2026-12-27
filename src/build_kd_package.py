"""Pack the paired series for Google Colab: colab/avd_kd_package.zip and the notebook kd_colab.ipynb that expects exactly this archive.

The archive holds the files named here and nothing else: the training tiles of A-D, their 24 golden frames with sizes and labels, and the code of
the series. It is read back and searched for control clips, keys, local paths and files outside the list. The public weights of the teacher are
not packed; the notebook downloads them from the Ultralytics release and compares the hash.
"""
import json
import re
import time
import zipfile

from avd.common import EVAL_CLIPS, FRAMES, GOLDEN, LABELS, ROOT, TRAIN_CLIPS, digest, load_json, sha256
from avd.kdrun import CODE, RULE_CODE, SMOKE, TILES, ULTRALYTICS, Plan, protocol
from avd.trainset import check_fold, tile_files

PACKAGE = ROOT / "colab" / "avd_kd_package.zip"
NOTEBOOK = ROOT / "colab" / "kd_colab.ipynb"
CODE_FILES = [*CODE, *RULE_CODE, *(f"src/avd/{m}.py" for m in ("__init__", "archive", "merging", "review_boxes")), "colab/kd_train.py",
              "colab/requirements-colab.txt"]
TILE_NAME = r"[ABCD]_\d{5}_\d+_\d+"
DATA_NAME = re.compile(rf"data/(golden\.json|labels/[ABCD]\.json|frames/[ABCD]/(\d{{5}}\.jpg|meta\.json)|"
                       rf"yolo_v2/(images/train/{TILE_NAME}\.jpg|labels/train/{TILE_NAME}\.txt))")
SECRETS = re.compile(rb"sk-ant-|ghp_|github_pat_|hf_[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}|API_KEY\s*=\s*\S")
LOCAL = re.compile(rb"/Users/|/home/[a-z]|/private/|[A-Z]:\\\\Users")


def package_files() -> list[str]:
    """Paths from the project root, in a fixed order."""
    golden = load_json(GOLDEN)
    rel = lambda p: p.relative_to(ROOT).as_posix()
    return sorted([*CODE_FILES, rel(GOLDEN), *(rel(LABELS / f"{c}.json") for c in TRAIN_CLIPS), *(rel(p) for p in tile_files(TILES)),
                   *(rel(FRAMES / c / n) for c in TRAIN_CLIPS for n in [*golden[c], "meta.json"])])  # meta.json: the distance needs the frame size


def inspect(archive, control_hashes: set[str]) -> dict:
    """Everything wrong with an archive, judged by its content only; raises with the list."""
    import hashlib
    wrong = []
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            wrong.append("the archive is damaged")
        manifest = json.loads(z.read("MANIFEST.json"))
        names = set(z.namelist()) - {"MANIFEST.json"}
        if names != set(manifest["files"]):
            wrong.append("the list of files differs from the content")
        for n in sorted(names):
            body = z.read(n)
            h = hashlib.sha256(body).hexdigest()
            if h != manifest["files"].get(n):
                wrong.append(f"{n}: another hash than on the list")
            if n not in CODE_FILES and not DATA_NAME.fullmatch(n):
                wrong.append(f"{n}: a file that does not belong here")
            if h in control_hashes or any(part in EVAL_CLIPS or part.split("_")[0] in EVAL_CLIPS for part in re.split(r"[/.]", n)):
                wrong.append(f"{n}: data of a control clip")
            if not n.endswith(".jpg") and (SECRETS.search(body) or LOCAL.search(body)):
                wrong.append(f"{n}: a key or a local path inside")
    if wrong:
        raise ValueError("the package is refused:\n  " + "\n  ".join(wrong[:20]))
    return manifest


def build() -> dict:
    check_fold(TILES, TILES, "")  # exactly the four training clips
    files, plan = package_files(), Plan()
    about = {"built": time.strftime("%Y-%m-%d"), "protocol_id": digest(protocol(plan)), "protocol": protocol(plan), "files": {f: sha256(ROOT / f) for f in files}}
    tmp = PACKAGE.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as z:
        for f in files:
            info = zipfile.ZipInfo(f, (2026, 1, 1, 0, 0, 0))  # fixed dates: the same content gives the same archive
            info.compress_type = zipfile.ZIP_STORED if f.endswith(".jpg") else zipfile.ZIP_DEFLATED
            z.writestr(info, (ROOT / f).read_bytes())
        info = zipfile.ZipInfo("MANIFEST.json", (2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, json.dumps(about, sort_keys=True))
    control = {sha256(p) for c in EVAL_CLIPS for p in [*(FRAMES / c).glob("*.jpg"), LABELS / f"{c}.json"] if p.is_file()}
    inspect(tmp, control)
    tmp.replace(PACKAGE)
    return about


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip()}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()}


def notebook(package_sha256: str, full_id: str, smoke_id: str) -> dict:
    """`full_id`, `smoke_id`: protocols of the two kinds of series; the driver names their folders in the same way."""
    full = f"full-{full_id[:12]}"
    cells = [md(f"""
# Дистиляція YOLO26x → wide: уся серія в одному ноутбуці

Ноутбук сам проходить п'ять кроків:

1. Перевіряє пакет і GPU та робить короткі справжні навчання на кожному розбитті.
2. Навчає `wide` (474 131 параметр) з нуля 8 разів: на кожному розбитті без учителя (`control`) і з учителем (`kd`).
3. Вибирає варіант і поріг за правилом, яке я записав до навчання.
4. Один раз навчає обраний варіант на всіх записах A–D.
5. Складає все в один файл.

| Навчання | Перевірка |
|---|---|
| B, C, D | A |
| A, C, D | B |
| A, B, D | C |
| A, B, C | D |

Варіанти `control` і `kd` відрізняються лише доданком дистиляції. Контрольних записів у пакеті немає.

**Як запустити**

1. Покладіть `avd_kd_package.zip` у теку `Мій диск/avd_kd`.
2. Виберіть «Середовище виконання» → «Змінити тип середовища» (Runtime → Change runtime type) → **L4 GPU**.
3. Натисніть «Середовище виконання» → «Виконати все» (Runtime → Run all) і дозвольте доступ до Google Диска. Вкладку тримайте відкритою.

Наприкінці заберіть один файл: `avd_kd/{full}/avd_kd_results_{full}.zip`.

**Якщо сеанс перервався,** знову виберіть L4 і натисніть «Виконати все». Кожне завершене навчання вже лежить на Диску й не повториться.
Якщо перевірка на кроці 1 не пройде, ноутбук зупиниться до довгої серії й покаже причину.
"""), code(f"""
WITH_KD = True      # False: лише контроль, якщо перевірка дистиляції не пройшла
FINAL = True        # False: зупинитися після вибору, без фінального навчання
SEEDS = [0]         # [0, 1, 2]: повтори, серія довша втричі; вирішуйте до першого запуску, бо вибір робиться один раз
SMOKE = False       # True: проба за кілька хвилин в окремій теці, її числа нічого не означають
RELEASE_GPU = True  # наприкінці від'єднати середовище, щоб GPU не працював даремно

DRIVE_DIR = "/content/drive/MyDrive/avd_kd"
PACKAGE_SHA256 = "{package_sha256}"
FULL, TRIAL = "{full}", "smoke-{smoke_id[:12]}"  # теки повної й пробної серій цього пакета
"""), code("""
import hashlib, os, shutil, subprocess, sys, zipfile
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules or Path("/content").is_dir()
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
# Поза Colab (проба на своєму комп'ютері) теки задають змінні середовища
OUT = Path(os.environ.get("AVD_OUT", DRIVE_DIR))
WORK = Path(os.environ.get("AVD_WORK", "/content/avd_kd"))
SMOKE = SMOKE or os.environ.get("AVD_SMOKE") == "1"
SERIES = OUT / (TRIAL if SMOKE else FULL)


def run(*args):
    \"\"\"Показує вивід команди й зупиняє ноутбук, якщо вона завершилася з помилкою.\"\"\"
    p = subprocess.Popen([str(a) for a in args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONUTF8": "1"}, cwd=WORK if WORK.is_dir() else None)
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
    finally:
        if p.poll() is None and sys.exc_info()[0]:
            p.terminate()
    if p.wait():
        raise RuntimeError(f"команда завершилася з кодом {p.returncode}, причина вище")


def is_mine(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest() == PACKAGE_SHA256


OUT.mkdir(parents=True, exist_ok=True)
packages = sorted(OUT.glob("avd_kd_package*.zip"))  # поруч із давнішим пакетом Диск може назвати новий «avd_kd_package (1).zip»
if not packages:
    raise FileNotFoundError(f"У {OUT} немає пакета: покладіть avd_kd_package.zip у теку avd_kd на Диску й виконайте все ще раз")
package = next((p for p in packages if is_mine(p)), None)
if package is None:
    raise ValueError("Пакет на Диску не від цього ноутбука або завантажився не повністю: завантажте avd_kd_package.zip ще раз")
shutil.rmtree(WORK, ignore_errors=True)
with zipfile.ZipFile(package) as z:
    z.extractall(WORK)
print("код і дані:", WORK)
print("результати:", SERIES)
"""), code("""
if IN_COLAB:
    run(sys.executable, "-m", "pip", "install", "-q", "-r", WORK / "colab" / "requirements-colab.txt")

settings = ["--out", OUT, "--seeds", *SEEDS] + ([] if WITH_KD else ["--without-kd"]) + (["--smoke"] if SMOKE else [])
if os.environ.get("AVD_DEVICE"):
    settings += ["--device", os.environ["AVD_DEVICE"], "--workers", "0"]
if os.environ.get("AVD_TEACHER"):
    settings += ["--teacher", os.environ["AVD_TEACHER"]]


def step(name):
    run(sys.executable, WORK / "colab" / "kd_train.py", name, *settings)
"""), md("""
## 1. Перевірка перед серією

По два короткі навчання на кожному розбитті, з повним зворотним проходом. Вони показують, що обидва варіанти стартують з однакових ваг
і бачать однакові пакети, що вчитель не змінюється, а втрати скінченні. Наприкінці ноутбук друкує прогноз тривалості.
"""), code("""
step("check")
"""), md("""
## 2. Вісім навчань
"""), code("""
step("run")
step("pack")
"""), md("""
## 3. Вибір за записаним правилом

Правило дивиться лише на прогнози для відкладених записів A–D. Вибір робиться один раз.
"""), code("""
step("choose")
"""), md("""
## 4. Фінальне навчання обраного варіанта на A–D
"""), code("""
if FINAL:
    step("final")
"""), md("""
## 5. Один файл із результатом
"""), code("""
step("collect")
result = SERIES / f"avd_kd_results_{SERIES.name}.zip"
with zipfile.ZipFile(result) as z:
    assert z.testzip() is None, f"файл {result} пошкоджений"
    print(*z.namelist(), sep="\\n")
print(f"Заберіть цей файл ({result.stat().st_size / 1e6:.1f} МБ): {result}")
"""), code("""
if IN_COLAB:
    drive.flush_and_unmount()  # чекає, доки всі файли передадуться на Диск
    if RELEASE_GPU:
        from google.colab import runtime
        runtime.unassign()
""")]
    for i, c in enumerate(cells):
        c["id"] = f"kd-{i:02d}"
    meta = {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"}}
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}


def main():
    about = build()
    h = sha256(PACKAGE)
    NOTEBOOK.write_text(json.dumps(notebook(h, about["protocol_id"], digest(protocol(SMOKE))), ensure_ascii=False, indent=1) + "\n")
    print(f"{PACKAGE.relative_to(ROOT)}: {len(about['files'])} files, {PACKAGE.stat().st_size / 1e6:.0f} MB, sha256 {h}")
    print(f"protocol {about['protocol_id'][:12]}, ultralytics {ULTRALYTICS}, notebook {NOTEBOOK.name}")


if __name__ == "__main__":
    main()
