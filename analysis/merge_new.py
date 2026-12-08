"""Append the new a rented CPU server runs (runs/new.jsonl, train.py rows) to runs/rows.jsonl in run-index format."""
import json, os
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = [json.loads(l) for l in open(os.path.join(PACK, "runs", "index_rows.jsonl"))]
out = open(os.path.join(PACK, "runs", "rows.jsonl"), "w")
for r in base:
    out.write(json.dumps(r) + "\n")
n = 0
for l in open(os.path.join(PACK, "runs", "new.jsonl")):
    r = json.loads(l)
    if r["tag"].startswith("repro"):
        continue   # repeat of an existing cell, used only as a reproduction check
    c = r["config"]
    kd = {k: c[k] for k in ("d", "layers", "heads", "seq", "batch", "steps", "lr", "unique_tokens", "eval_tokens")}
    out.write(json.dumps({"kd": kd, "params": r["params"], "nonemb_params": r["nonemb_params"], "val_loss": r["val_loss"],
                          "diverged": r["diverged"], "wall_s": r["seconds"], "device": "cpu a rented CPU server",
                          "src": "scarce-text-width-starter/runs/new.jsonl:" + r["tag"]}) + "\n")
    n += 1
print(len(base), "reused +", n, "new")
