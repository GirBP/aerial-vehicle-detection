from disputed import *
from zoom import zoom
if __name__ == "__main__":
    obj = pickle.load(open(S / "objects.pkl", "rb")); obj.sort(key=lambda g: (-len({x[0] for x in g["m"]}), g["p"][1])); pickle.dump(obj, open(S / "objects.pkl", "wb"))
    reg = {str(i + 1): [[FR[k - 1], b] for k, b, _, _ in g["m"]] for i, g in enumerate(obj)}; (S / "obj.json").write_text(json.dumps(reg)); print(len(zoom(reg, list(range(1, len(obj) + 1)), str(S / "z_obj"))), [len({x[0] for x in g["m"]}) for g in obj][:40])
