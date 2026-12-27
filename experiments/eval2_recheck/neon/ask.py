"""One question to a Gemini model about a few pictures, through the Antigravity CLI. The model sees a folder with those pictures only and may
only look at them: commands, writes, the network and the project folder are denied. The raw stream is kept next to the answer."""
import json, shutil, subprocess, time
from pathlib import Path
HERE = Path(__file__).parent; WORK = Path("scratch/neon"); AGY = Path.home() / ".local/bin/agy"
WHAT = ["one", "several", "misfit", "none", "unsure"]
SCHEMA = {"type": "object", "properties": {"answers": {"type": "array", "items": {"type": "object", "properties": {
    "n": {"type": "integer"}, "what": {"type": "string", "enum": WHAT}}, "required": ["n", "what"]}}}, "required": ["answers"]}
PROMPT = """Open the images {files} in this folder with your file viewing tool and look closely at every cell. They are already enlarged; do not crop or process them, just look.
They are contact sheets of crops from drone video. The number of a cell stands above it. In the middle of each cell yellow corner marks outline a candidate box.
For every number say what the corner marks outline:
- "one": exactly one motor vehicle (car, van, truck, bus or trailer) and the marks fit it, or fit the visible part of it if something hides the rest;
- "several": two or more vehicles inside the same marks;
- "misfit": there is a vehicle, but the marks cover only a part of a larger vehicle or are shifted off it;
- "none": no vehicle inside the marks (road, sign, shadow, tree, roof, pole, road marking, something else);
- "unsure": the picture does not let you decide.
Vehicles outside the marks do not matter. Answer at once after looking. Give one answer for each of the numbers {numbers}."""

def ask(name, pictures, numbers=None, model="gemini-4-neon", effort="high", prompt=PROMPT, schema=SCHEMA, limit=560):
    out = HERE / "answers" / f"{name}.json"
    if out.exists(): return json.loads(out.read_text())
    box = WORK / name; shutil.rmtree(box, ignore_errors=True); box.mkdir(parents=True); files = [f"picture{i + 1}.jpg" for i in range(len(pictures))]
    for f, p in zip(files, pictures): shutil.copy2(p, box / f)
    prompt = prompt.replace("{files}", ", ".join(files)).replace("{numbers}", f"{min(numbers)}-{max(numbers)}" if numbers else "")
    cmd = [str(AGY), "-p", prompt, "--model", model, "--effort", effort, "--settings", str(HERE / "settings.json"), "--output-format", "stream-json", "--json-schema", json.dumps(schema)]
    (HERE / "raw").mkdir(exist_ok=True); raw, err = HERE / "raw" / f"{name}.ndjson", HERE / "raw" / f"{name}.err"; t = time.time()
    with raw.open("w") as o, err.open("w") as e: subprocess.run(cmd, cwd=box, stdout=o, stderr=e, timeout=limit, stdin=subprocess.DEVNULL)
    ev = [json.loads(x) for x in raw.read_text().splitlines() if x.startswith("{")]; res = next((e["result"] for e in ev if e.get("event") == "result"), {})
    if res.get("status") != "SUCCESS" or not res.get("structured_output"): raise RuntimeError(f"{name}: {res.get('status')} {res.get('error')} {err.read_text()[-300:]}")
    tools = [e["step_update"]["tool_name"] + ("" if e["step_update"]["state"] == "DONE" else ":denied") for e in ev if e.get("event") == "step_update" and e["step_update"].get("tool_name") and e["step_update"]["state"] in ("DONE", "ERROR")]
    d = {"name": name, "model": model, "effort": effort, "seconds": round(time.time() - t, 1), "usage": res["usage"], "tools": tools, "answer": res["structured_output"]}
    out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(d)); return d
