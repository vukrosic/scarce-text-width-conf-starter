"""Published and simple rules for the best width d* at a fixed number of unique tokens.

Needs runs/best_width.json (from best_width.py). For every (steps, unique tokens) setting with an
interior best width it predicts d* by five rules and reports the error in log2(d*) (octaves).

1. Muennighoff et al. 2023: extra parameters and repeated tokens only lose value, never hurt,
   so at a fixed step budget the predicted best width is the widest one tested.
2. 20 unique tokens per parameter (Hoffmann et al. 2022 ratio applied to unique tokens).
3. Repeated-token cost law of arXiv 2610.05591 with its published coefficient:
   L(d) = L_fresh(d) + c * z^1.07, z = (R - 1) * N / U, c = 0.0203 bits per byte.
4. The same law with c refit on our runs (one number for all settings).
5. Epochs alone: log d* = a + b log R, fit on the 488-step budget, applied to the other budgets.
"""
import json, math, os
import numpy as np

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NONEMB = {16: None, 24: 20976, 32: 40256, 48: 83376, 64: 160288, 96: 332544, 128: 603104, 192: 1328544}
BYTES_PER_TOKEN = 4.41315 / (2.51643 * math.log(2))   # from one row's loss and bits per byte
C_PUB = 0.0203 * math.log(2) * BYTES_PER_TOKEN       # 0.0203 bpb in nats per token


def nonemb(d):
    if NONEMB.get(d):
        return NONEMB[d]
    return 36.4 * d * d   # 3 layers; matches the table within 1%


def vertex_d(ds, L):
    i = int(np.argmin(L))
    if i in (0, len(ds) - 1):
        return float(ds[i])
    x = [math.log(ds[j]) for j in (i - 1, i, i + 1)]
    a, b, c = np.polyfit(x, L[i - 1:i + 2], 2)
    return math.exp(min(max(-b / (2 * a), x[0]), x[2])) if a > 0 else float(ds[i])


def main():
    res = json.load(open(os.path.join(PACK, "runs", "best_width.json")))
    fresh = {}
    for x in res:
        if abs(x["epochs"] - 1) < 0.05:
            fresh[x["steps"]] = dict(zip(x["widths"], x["best_loss"]))
    inter = [x for x in res if not x["edge"] and x["steps"] in fresh and x["epochs"] > 1.5]

    def law_pred(x, c):
        f = fresh[x["steps"]]
        ds = [d for d in x["widths"] if d in f]
        R, U = x["epochs"], x["unique"]
        L = [f[d] + c * ((R - 1) * nonemb(d) / U) ** 1.07 for d in ds]
        return vertex_d(ds, L), ds, L

    # refit c: least squares on the loss of every cell with a fresh partner
    def loss_err(c):
        e = []
        for x in res:
            if x["steps"] not in fresh or x["epochs"] < 1.5:
                continue
            _, ds, L = law_pred(x, c)
            meas = dict(zip(x["widths"], x["best_loss"]))
            e += [(meas[d] - l) for d, l in zip(ds, L)]
        return float(np.sqrt(np.mean(np.square(e))))
    cs = np.exp(np.linspace(math.log(1e-3), math.log(10), 400))
    c_fit = float(cs[int(np.argmin([loss_err(c) for c in cs]))])

    s488 = [x for x in inter if x["steps"] == 488]
    if len(s488) >= 2:
        b, a = np.polyfit([math.log(x["epochs"]) for x in s488], [math.log(x["d_star"]) for x in s488], 1)
    else:
        a, b = float("nan"), float("nan")

    out = {"c_published_nats": C_PUB, "c_fit_nats": c_fit, "loss_rmse_published": loss_err(C_PUB),
           "loss_rmse_fit": loss_err(c_fit), "epochs_rule": {"a": a, "b": b}, "settings": []}
    for x in inter:
        dmax = max(x["widths"])
        p = {"steps": x["steps"], "unique": x["unique"], "epochs": x["epochs"], "measured": x["d_star"],
             "muennighoff": float(dmax),
             "tok20": math.sqrt(x["unique"] / 20 / 36.4),
             "law_published": law_pred(x, C_PUB)[0],
             "law_fit": law_pred(x, c_fit)[0],
             "epochs_only": math.exp(a + b * math.log(x["epochs"]))}
        out["settings"].append(p)
    names = ["muennighoff", "tok20", "law_published", "law_fit", "epochs_only"]
    out["mean_abs_octaves"] = {}
    for n in names:
        errs = [abs(math.log2(p[n] / p["measured"])) for p in out["settings"]]
        held = [abs(math.log2(p[n] / p["measured"])) for p in out["settings"] if p["steps"] != 488]
        out["mean_abs_octaves"][n] = {"all": float(np.mean(errs)), "not_488": float(np.mean(held)) if held else None}
    json.dump(out, open(os.path.join(PACK, "runs", "rules.json"), "w"), indent=1)
    print(f"c published {C_PUB:.4f} nats, fit {c_fit:.4f}; loss rmse {out['loss_rmse_published']:.3f} -> {out['loss_rmse_fit']:.3f}")
    print(f"epochs rule (488 steps): d* = {math.exp(a):.0f} * R^{b:.2f}")
    for p in out["settings"]:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in p.items()})
    for n, v in out["mean_abs_octaves"].items():
        print(n, v)


if __name__ == "__main__":
    main()
