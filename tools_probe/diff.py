import json, sys, pathlib, collections
import numpy as np
old, new = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
def walk(v, p=()):
    if isinstance(v, dict):
        for k, x in v.items(): yield from walk(x, p + (k,))
    elif isinstance(v, list):
        for i, x in enumerate(v): yield from walk(x, p + (i,))
    else: yield p, v
for f in sorted(old.rglob("*.json")):
    name = f.relative_to(old)
    a, b = dict(walk(json.loads(f.read_text()))), dict(walk(json.loads((new / name).read_text())))
    if a.keys() != b.keys(): print("KEYS", name, list(a.keys() ^ b.keys())[:5])
    worst = collections.defaultdict(lambda: (0, None, None, None, 0, 0))
    for p in a.keys() & b.keys():
        x, y = a[p], b[p]
        key = next((k for k in reversed(p) if isinstance(k, str)), "")
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y))
        d = abs(x - y) if numeric else float(x != y) * 1e9
        w = worst[(key, type(x).__name__)]
        n = w[5] + (d > 0)
        worst[(key, type(x).__name__)] = (d, p, x, y, w[4] + 1, n) if d > w[0] else (*w[:4], w[4] + 1, n)
    out = {k: w for k, w in worst.items() if w[0] > 0}
    print("==", name, "keys", len(worst), "with a difference", len(out))
    for (k, t), (d, p, x, y, n, c) in sorted(out.items(), key=lambda i: -i[1][0]):
        print(f"   {k} ({t}): {d:.3g} at {'/'.join(map(str, p))[-90:]}: {str(x)[:24]} -> {str(y)[:24]}; {c} of {n}")
for f in sorted(old.rglob("*.npz")):
    name = f.relative_to(old)
    if not (new / name).exists():
        print("MISSING", name); continue
    with np.load(f, allow_pickle=False) as a, np.load(new / name, allow_pickle=False) as b:
        if set(a.files) != set(b.files): print("ARRAYS", name)
        worst = collections.defaultdict(lambda: [0.0, 0, 0.0, 0.0])
        for k in a.files:
            if a[k].dtype.kind not in "fiu": continue
            d = np.abs(a[k].astype(float) - b[k].astype(float)); d = d[np.isfinite(d)]
            rel = d / np.maximum(np.abs(a[k].astype(float)[np.isfinite(a[k].astype(float))]), 1e-12)
            kind = k.split("/")[-1] if "scores" in k or "/" not in k else ("p " + k.split("/")[-2] if k.split("/")[-2] in ("changed","source","exploratory") else k.split("/")[-1])
            w = worst[f"{kind} {a[k].ndim}d"]
            if d.size: w[0], w[1], w[2], w[3] = max(w[0], d.max()), w[1] + 1, max(w[2], d.mean()), max(w[3], rel.max())
        print("==", name); [print(f"   {k}: max {w[0]:.3g}, largest mean {w[2]:.3g}, rel {w[3]:.3g}, arrays {w[1]}") for k, w in sorted(worst.items())]
