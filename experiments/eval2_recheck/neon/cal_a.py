import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from ask import ask
from sheets import sheet
pick = json.loads((HERE.parent / "blind_truth.json").read_text()); (HERE / "sheets").mkdir(exist_ok=True)
parts = [list(range(i, i + 30)) for i in (0, 30, 60)]
for k, p in enumerate(parts): sheet([(i + 1, [(pick[i][0], pick[i][1])]) for i in p], HERE / f"sheets/cal_a_{k}.jpg", 6 * 240 + 4, 1, 230)
if __name__ == "__main__":
    model, effort, tag = sys.argv[1:4]
    with ThreadPoolExecutor(3) as ex: R = list(ex.map(lambda k: ask(f"cal_a_{k}_{tag}", HERE / f"sheets/cal_a_{k}.jpg", [i + 1 for i in parts[k]], model, effort), range(3)))
    A = {a["n"]: a["what"] for r in R for a in r["answer"]["answers"]}; assert sorted(A) == list(range(1, 91)), sorted(set(range(1, 91)) ^ set(A))
    good = {i + 1: pick[i][2] >= .5 for i in range(90)}; same = [i for i in A if (A[i] == "one") == good[i]]
    print(tag, "agree with the person:", len(same), "of 90; steps", sorted({s for r in R for s in r["steps"]}), "seconds", [r["seconds"] for r in R], "tokens", [r["usage"]["total_tokens"] for r in R])
    print("  says vehicle, person has none there:", [i for i in A if A[i] == "one" and not good[i]]); print("  rejects a true box:", [(i, A[i]) for i in A if A[i] != "one" and good[i]])
