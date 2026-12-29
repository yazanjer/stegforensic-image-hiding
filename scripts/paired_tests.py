"""Pre-registered statistics (PREREGISTRATION.md section 7) -> docs/PAIRED_TESTS.md + docs/paired_tests.json.

Fidelity/recovery: paired per-image Wilcoxon signed-rank tests of StegForensic against e1_txf_n1 (paper 1,
final checkpoints, per-image values averaged over the 3 seeds), Holm correction within each table.
Ablations (seed 0 only): the same tests against e2_sf_full-s0, Holm within the ablation table.
Detection: AUC difference StegForensic - e1_txf_n1 for the same detector type and seed, with a 95 %
bootstrap CI over cover/stego pairs (pairs resampled jointly), mean over seeds.

All inputs are read from results/<run>/ (eval/per_image_final.csv, scores.csv); the paper-1 runs
e1_txf_n1-s{0,1,2} are included there.
Usage (repo root): python scripts/paired_tests.py
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [0, 1, 2]
SETS = ["coco", "div2k"]
CHANNELS = ["png", "jpeg90", "jpeg75", "jpeg50"]
ABL = ["e2_abl_advnone-s0", "e2_abl_advsrnet-s0", "e2_abl_nobands-s0"]
rng = np.random.default_rng(20261219)


def show(repo, run, path):
    p = Path(repo) / path
    return p.read_text() if p.exists() else None


def per_image(repo, run):
    txt = show(repo, run, f"results/{run}/eval/per_image_final.csv")
    return None if txt is None else pd.read_csv(io.StringIO(txt))


def col(df, st, ch, m):
    return df[(df.set == st) & (df.channel == ch)].sort_values("group")[m].to_numpy()


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (len(ps) - i) * ps[k])
        adj[k] = min(1.0, run)
    return adj


def paired(a, b):
    d = a - b
    w = stats.wilcoxon(a, b)
    bm = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    return {"n": len(d), "mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(d.mean()),
            "ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
            "p": float(w.pvalue), "frac_a_better": float((d > 0).mean())}


def table(rows_a, rows_b, label_a):
    out = []
    for st in SETS:
        out.append((f"{st} stego PSNR", paired(col(rows_a, st, "png", "stego_psnr"), col(rows_b, st, "png", "stego_psnr"))))
        for ch in CHANNELS:
            out.append((f"{st} recovery PSNR {ch}",
                        paired(col(rows_a, st, ch, "rec_psnr_mean"), col(rows_b, st, ch, "rec_psnr_mean"))))
    adj = holm([r["p"] for _, r in out])
    for (_, r), p in zip(out, adj):
        r["p_holm"] = float(p)
    return out


def seed_mean(dfs):
    base = dfs[0].copy()
    num = ["stego_psnr", "rec_psnr_mean"]
    base[num] = np.mean([d[num].to_numpy() for d in dfs], axis=0)
    return base


def auc(c, s):
    # AUC = P(stego score > cover score) + 0.5 P(tie)
    y = np.r_[np.zeros(len(c)), np.ones(len(s))]
    return float(stats.mannwhitneyu(s, c).statistic / (len(c) * len(s))) if len(c) else float("nan")


def scores(repo, run):
    txt = show(repo, run, f"results/{run}/scores.csv")
    return None if txt is None else pd.read_csv(io.StringIO(txt))


def auc_diff(e1_repo):
    out = {}
    for det in ["srnet", "zhunet"]:
        for st in ["coco", "div2k", "boss"]:
            diffs, boots, a_sf, a_e1 = [], [], [], []
            for s in SEEDS:
                A = scores(ROOT, f"sa-e2_sf_full-s{s}-{det}-s0")
                B = scores(ROOT, f"sa-e1_txf_n1-s{s}-{det}-s0")
                if A is None or B is None:
                    continue
                A, B = A[A.set == st].sort_values("index"), B[B.set == st].sort_values("index")
                ca, sa, cb, sb = (x.to_numpy() for x in (A.cover_score, A.stego_score, B.cover_score, B.stego_score))
                a1, a2 = auc(ca, sa), auc(cb, sb)
                a_sf.append(a1); a_e1.append(a2); diffs.append(a1 - a2)
                n = len(ca)
                bd = []
                for _ in range(1000):
                    i = rng.integers(0, n, n)
                    bd.append(auc(ca[i], sa[i]) - auc(cb[i], sb[i]))
                boots.append(np.array(bd))
            if diffs:
                bm = np.mean(boots, axis=0)
                out[f"{det}|{st}"] = {"seeds": len(diffs), "auc_sf": float(np.mean(a_sf)), "auc_e1": float(np.mean(a_e1)),
                                      "diff": float(np.mean(diffs)),
                                      "ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]}
    return out


def fmt_table(title, rows, la, lb):
    s = [f"### {title}", "", f"| Comparison | n | {la} | {lb} | Diff (95% CI) | Share {la} better | p (Holm) |",
         "|---|---|---|---|---|---|---|"]
    for name, r in rows:
        s.append(f"| {name} | {r['n']} | {r['mean_a']:.2f} | {r['mean_b']:.2f} | {r['diff']:+.2f} "
                 f"({r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}) | {r['frac_a_better']:.2f} | {r['p_holm']:.1e} |")
    return "\n".join(s) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-repo", default=str(ROOT))
    a = ap.parse_args()
    e1 = seed_mean([per_image(a.e1_repo, f"e1_txf_n1-s{s}") for s in SEEDS])
    sf_runs = [per_image(ROOT, f"e2_sf_full-s{s}") for s in SEEDS]
    sf = seed_mean(sf_runs)
    res = {"sf_vs_e1": table(sf, e1, "SF"), "ablations": {}, "auc": auc_diff(a.e1_repo)}
    md = ["# Paired tests (pre-registered, section 7)", "",
          "Generated by `scripts/paired_tests.py` from results/ (final checkpoints). PSNR in dB.", "",
          fmt_table("StegForensic (3-seed mean per image) vs paper-1 TransXFuse e1_txf_n1 (3-seed mean)",
                    res["sf_vs_e1"], "SF", "E1")]
    fh_runs = [per_image(ROOT, f"e2_abl_advnone-s{s}") for s in SEEDS]
    fh_runs = [d for d in fh_runs if d is not None]
    if fh_runs:
        fh = seed_mean(fh_runs)
        res["fh_vs_e1"] = table(fh, e1, "FH")
        md.append(fmt_table(f"Frequency head without adversaries (e2_abl_advnone, {len(fh_runs)}-seed mean per image) "
                            "vs paper-1 TransXFuse e1_txf_n1 (3-seed mean)", res["fh_vs_e1"], "FH", "E1"))
    abl_rows = []
    for run in ABL:
        df = per_image(ROOT, run)
        if df is None:
            md.append(f"{run}: not available yet.\n")
            continue
        for st in SETS:
            abl_rows.append((f"{run} {st} stego PSNR", paired(col(df, st, "png", "stego_psnr"), col(sf_runs[0], st, "png", "stego_psnr"))))
            abl_rows.append((f"{run} {st} recovery PSNR png",
                             paired(col(df, st, "png", "rec_psnr_mean"), col(sf_runs[0], st, "png", "rec_psnr_mean"))))
    if abl_rows:
        adj = holm([r["p"] for _, r in abl_rows])
        for (_, r), p in zip(abl_rows, adj):
            r["p_holm"] = float(p)
        res["ablations"] = abl_rows
        md.append(fmt_table("Ablations (seed 0) vs full StegForensic seed 0", abl_rows, "Abl", "SF-s0"))
    md += ["### Detection: AUC difference StegForensic - e1_txf_n1 (fresh detectors, mean over seeds)", "",
           "| Detector | Test set | Seeds | AUC SF | AUC E1 | Diff (95% bootstrap CI) |", "|---|---|---|---|---|---|"]
    for k, r in res["auc"].items():
        d, st = k.split("|")
        md.append(f"| {d} | {st} | {r['seeds']} | {r['auc_sf']:.4f} | {r['auc_e1']:.4f} | {r['diff']:+.4f} "
                  f"({r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}) |")
    (ROOT / "docs/PAIRED_TESTS.md").write_text("\n".join(md) + "\n")
    (ROOT / "docs/paired_tests.json").write_text(json.dumps(
        {k: (dict(v) if k == "auc" else [[n, r] for n, r in v]) for k, v in res.items()}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
