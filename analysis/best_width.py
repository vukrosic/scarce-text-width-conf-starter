"""Best width at a fixed number of unique tokens.

Reads runs/rows.jsonl (reused rows from the shared run index plus new runs), keeps the
3-layer, sequence 128, batch 16 family, and for every (steps, unique tokens, width) takes the
best loss over the learning-rate grid (parabola in log lr through the best 3 points when the
best lr is interior). Then, for every (steps, unique tokens), the best width d* is the vertex of a
parabola in log width through the best width and its two neighbours (only when the best width is
interior). Writes runs/best_width.json.
"""
import json, math, os, sys, collections
import numpy as np

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK_PER_STEP = 16 * 128


def load():
    rows = [json.loads(l) for l in open(os.path.join(PACK, "runs", "rows.jsonl"))]
    out = []
    for r in rows:
        if r.get("diverged") or r.get("val_loss") is None:
            continue
        out.append(r)
    return out


def vertex(xs, ys):
    """vertex of the parabola through 3 points (x in log space); None if not a minimum"""
    a, b, c = np.polyfit(xs, ys, 2)
    if a <= 0:
        return None, None
    xv = -b / (2 * a)
    if not (min(xs) <= xv <= max(xs)):
        xv = min(max(xv, min(xs)), max(xs))
    return xv, a * xv * xv + b * xv + c


def best_over_lr(lr_loss):
    lrs = sorted(lr_loss)
    ls = [lr_loss[x] for x in lrs]
    i = int(np.argmin(ls))
    edge = i in (0, len(lrs) - 1)
    if edge or len(lrs) < 3:
        return ls[i], lrs[i], True
    xv, yv = vertex([math.log(lrs[j]) for j in (i - 1, i, i + 1)], ls[i - 1:i + 2])
    if xv is None:
        return ls[i], lrs[i], False
    return min(yv, ls[i]), math.exp(xv), False


def main():
    rows = load()
    g = collections.defaultdict(dict)
    for r in rows:
        k = r["kd"]
        key = (k["steps"], k["unique_tokens"], k["d"])
        lr = k["lr"]
        g[key][lr] = min(g[key].get(lr, 9e9), r["val_loss"])
    cells = {}
    for key, lr_loss in g.items():
        L, lr, edge = best_over_lr(lr_loss)
        cells[key] = {"loss": L, "lr": lr, "lr_edge": edge, "n_lr": len(lr_loss)}
    res = []
    for (s, u) in sorted(set((s, u) for s, u, d in cells)):
        ds = sorted(d for ss, uu, d in cells if (ss, uu) == (s, u))
        if len(ds) < 3:
            continue
        L = [cells[(s, u, d)]["loss"] for d in ds]
        i = int(np.argmin(L))
        edge = "low" if i == 0 else ("high" if i == len(ds) - 1 else "")
        dstar = ds[i]
        if not edge:
            xv, _ = vertex([math.log(ds[j]) for j in (i - 1, i, i + 1)], L[i - 1:i + 2])
            if xv is not None:
                dstar = math.exp(xv)
        any_lr_edge = any(cells[(s, u, d)]["lr_edge"] for d in ds[max(0, i - 1):i + 2])
        res.append({"steps": s, "unique": u, "tokens_seen": s * TOK_PER_STEP,
                    "epochs": s * TOK_PER_STEP / u, "widths": ds, "best_loss": L,
                    "best_lr": [cells[(s, u, d)]["lr"] for d in ds],
                    "lr_edge": [cells[(s, u, d)]["lr_edge"] for d in ds],
                    "d_star": dstar, "d_grid_best": ds[i], "edge": edge,
                    "lr_edge_near_best": any_lr_edge})
    json.dump(res, open(os.path.join(PACK, "runs", "best_width.json"), "w"), indent=1)
    for x in res:
        print(f"steps {x['steps']:5d} U {x['unique']:8d} R {x['epochs']:6.1f} d* {x['d_star']:6.1f} "
              f"{x['edge'] or 'interior':8s} lr_edge_near {x['lr_edge_near_best']} | "
              + " ".join(f"{d}:{l:.3f}{'*' if e else ''}" for d, l, e in zip(x['widths'], x['best_loss'], x['lr_edge'])))


if __name__ == "__main__":
    main()
