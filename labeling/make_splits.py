"""Source-disjoint, saree-level train/val/test split.

Input CSV: one row per PHOTO with columns saree_id, source_id, style, view, path (extra columns kept).
Output CSV: same rows plus a `split` column. Every photo of a saree, and every saree of a source,
lands in the same split. Sources are assigned greedily so each class gets close to the target share
in val and test. Usage: python make_splits.py photos.csv out.csv [--val 0.15 --test 0.15 --seed 0]
"""
import argparse, collections, csv, random, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.inp, newline="")))
    # sanity: a saree must have one source and one style
    s_src, s_sty = {}, {}
    for r in rows:
        for d, k in ((s_src, "source_id"), (s_sty, "style")):
            if d.setdefault(r["saree_id"], r[k]) != r[k]:
                sys.exit(f"saree {r['saree_id']} has conflicting {k}: {d[r['saree_id']]} vs {r[k]}")

    # sarees per (source, style)
    per_src = collections.defaultdict(collections.Counter)
    for sid, src in s_src.items():
        per_src[src][s_sty[sid]] += 1
    totals = collections.Counter(s_sty.values())
    want = {"test": a.test, "val": a.val}
    got = {sp: collections.Counter() for sp in ("train", "val", "test")}

    srcs = list(per_src)
    random.Random(a.seed).shuffle(srcs)
    srcs.sort(key=lambda s: -sum(per_src[s].values()))  # big sources first, ties random
    assign = {}
    for s in srcs:
        # useful sarees minus overshoot past the split's target share, over the classes this source covers
        def score(sp):
            t = 0.0
            for c, n in per_src[s].items():
                deficit = max(0.0, want[sp] * totals[c] - got[sp][c])
                t += min(n, deficit) - max(0.0, n - deficit)
            return t
        best = max(("test", "val"), key=score)
        sp = best if score(best) > 0 else "train"
        # keep at least half of every class in train
        if sp != "train" and any(got["val"][c] + got["test"][c] + n > 0.5 * totals[c] for c, n in per_src[s].items()):
            sp = "train"
        assign[s] = sp
        got[sp].update(per_src[s])

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["split"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "split": assign[r["source_id"]]})

    print("sarees per split and class (share of class):")
    for c in sorted(totals):
        print(f"  {c:20s}" + "".join(f" {sp}={got[sp][c]:4d} ({got[sp][c]/totals[c]:.0%})" for sp in ("train", "val", "test")))
    for c in totals:
        n_src = sum(1 for s in per_src if per_src[s][c])
        if n_src < 5:
            print(f"WARNING: {c} has only {n_src} sources; a source-disjoint test set for it will be thin.")


if __name__ == "__main__":
    main()
