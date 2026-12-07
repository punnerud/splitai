"""Summarize bench/rfs/results/qat.jsonl: accuracy by table bits, STE vs RFS.

    ./venv/bin/python bench/rfs/summarize.py
"""
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

rows = [json.loads(l) for l in open(Path(__file__).parent / "results" / "qat.jsonl")]
runs = defaultdict(list)
for r in rows:
    runs[(r["bits"], r["method"])].append(r)


def cell(rs, key):
    v = [100 * r[key] for r in rs if r[key] is not None]
    if not v:
        return "–"
    return f"{st.mean(v):.2f} ± {st.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"


print("| Table bits | Method | Runs | Accuracy % (clip) | Accuracy % (FHE wrap) | Outside table |")
print("|---|---|---|---|---|---|")
for (bits, method), rs in sorted(runs.items()):
    out = [r["outside_table"] for r in rs if r["outside_table"] is not None]
    print(f"| {bits or 'float'} | {method if bits else '–'} | {len(rs)} | {cell(rs, 'acc')} | "
          f"{cell(rs, 'acc_fhe')} | {f'{st.mean(out):.1e}' if out else '–'} |")

print("\nRFS minus STE, same seed (percentage points):")
for bits in sorted({b for b, _ in runs if b}):
    ste = {r["seed"]: r for r in runs.get((bits, "ste"), [])}
    rfs = {r["seed"]: r for r in runs.get((bits, "rfs"), [])}
    seeds = sorted(set(ste) & set(rfs))
    for key in ("acc", "acc_fhe"):
        d = [100 * (rfs[s][key] - ste[s][key]) for s in seeds]
        if d:
            print(f"  {bits} bits {key:8s} " + "  ".join(f"{x:+.2f}" for x in d) + f"   mean {st.mean(d):+.2f}")


def guard_table():
    """Accuracy under FHE semantics with 0-2 guard bits (qat_guard.jsonl)."""
    import json
    from pathlib import Path

    path = Path(__file__).parent / "results" / "qat_guard.jsonl"
    if not path.exists():
        return
    print("\n| Trained bits | Method | Clip % | " + " | ".join(
        f"+{g} guard: % (outside)" for g in (0, 1, 2)) + " |")
    print("|---|---|---|---|---|---|")
    rows = sorted((json.loads(line) for line in path.open()), key=lambda r: (r["bits"], r["method"]))
    for r in rows:
        cells = " | ".join(f"{g['acc'] * 100:.2f} ({g['outside']:.1e})" for g in r["fhe"])
        print(f"| {r['bits']} | {r['method']} | {r['acc'] * 100:.2f} | {cells} |")


guard_table()
