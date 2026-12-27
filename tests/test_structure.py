"""The dependency rule of CONTRIBUTING.md: scripts import the package, never each other; the package never imports scripts."""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
ALLOWED = {("review_app", "snap")}


def imported(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_scripts_do_not_import_scripts():
    scripts = {p.stem for p in SRC.glob("*.py")}
    bad = {(p.stem, m) for p in [*SRC.glob("*.py"), *(SRC / "avd").glob("*.py")] for m in imported(p) & scripts}
    assert bad <= ALLOWED
