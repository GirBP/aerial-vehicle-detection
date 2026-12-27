import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
from ask import ask
from sheets import sheet
from trial import quota
L = json.loads((HERE / "list_eval2.json").read_text()); PER = 30; calls = []
for k in range(0, len(L), PER):
    part, files = L[k:k + PER], []
    for j in range(0, len(part), 10):
        f = HERE / f"sheets/ev_{k // PER:02d}_{j // 10}.jpg"; sheet([(o["n"], [(o["frame"], o["b"])]) for o in part[j:j + 10]], f, 5 * 340 + 4, 1, 330); files.append(f)
    calls.append((f"ev_{k // PER:02d}", files, [o["n"] for o in part], "gemini-4-neon", "medium"))
MANY = {"type": "object", "properties": {"pictures": {"type": "array", "items": {"type": "object", "properties": {"file": {"type": "string"}, "vehicles": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}}}, "required": ["file", "vehicles"]}}}, "required": ["pictures"]}
FIND = """Open the images {files} in this folder with your file viewing tool, one after another. Each is an enlarged part of a drone video frame; do not crop or process them, just look.
In each picture detect every motor vehicle (car, van, truck, bus, trailer), including small, distant, dark, partly hidden ones and those cut by the picture edge. A truck with its trailer is one vehicle. In dense traffic go lane by lane and give every vehicle its own box. Skip motorcycles, bicycles, signs and shadows.
For each vehicle give a tight box around its visible part as [ymin, xmin, ymax, xmax], integers normalised to 0-1000 of that picture's height and width. One box per vehicle. Return one entry per picture."""
def one(c):
    t = time.time()
    try: return ask(*c)
    except Exception as e: return {"name": c[0], "error": str(e)[:300], "seconds": round(time.time() - t)}
if __name__ == "__main__":
    calls.append(("win4_a_neon_medium", [HERE / f"sheets/win_a_{i}.jpg" for i in range(4)], None, "gemini-4-neon", "medium", FIND, MANY)); q = quota(); t = time.time()
    with ThreadPoolExecutor(10) as ex: R = list(ex.map(one, calls))
    print("calls", len(calls), "seconds", round(time.time() - t), "quota", q, "->", quota(), "each", [r["seconds"] for r in R]); [print("failed", r["name"], r["error"]) for r in R if "error" in r]
