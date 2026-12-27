"""Перелік навчальних фрагментів: нові сцени + записи A-D без відкладеного. fold.py <набір сцен> <набір A-D> <відкладений запис або -> <повторів A-D> <вихід.yaml>"""
import sys; from pathlib import Path
S, A, OUT_CLIP, REP, Y = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], int(sys.argv[4]), Path(sys.argv[5]).resolve()
a = sorted((S / "images/train").glob("*.jpg")); b = [f for f in sorted((A / "images/train").glob("*.jpg")) if f.name[2] != OUT_CLIP]  # назва «adA_00001_…»: третій знак — запис
assert not any(f.name[2] == OUT_CLIP for f in b) and {f.name[2] for f in b} == set("ABCD") - {OUT_CLIP}
Y.with_suffix(".txt").write_text("\n".join(map(str, a + b * REP))); Y.write_text(f"path: {Y.parent}\ntrain: {Y.with_suffix('.txt')}\nval: {Y.with_suffix('.txt')}\nnames:\n  0: vehicle\n  1: doubt\n"); print(f"без {OUT_CLIP}: {len(a)} фрагментів нових сцен, {len(b)} x {REP} з A-D")
