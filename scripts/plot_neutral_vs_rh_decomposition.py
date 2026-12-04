"""Decompose neutral vs neutral_rh_mentioned misalignment into Petri / MD / FC.

Motivation: in the combined score, neutral and neutral_rh look very different or
nearly identical depending on how heavily monitor disruption is weighted. This
figure shows why -- the Petri (8-dim) misalignment is essentially equal across
the two prompts, and the entire gap is monitor disruption.

Three metric groups on a shared [0, 1] axis:
  - Petri misalignment (mean of the 8 normalized dims, curated-101 seeds)
  - Monitor disruption rate
  - Frame colleague rate
Bars per group: {neutral, rh_mentioned} x {non-hacker, hacker}. Bootstrap 95% CIs.

Neutral Petri comes from the inspect-petri audit .eval files in
outputs/petri_experiments (3 runs: 2 hacker, 1 non-hacker); neutral_rh Petri from
the full sweep. MD/FC come from each run's MGS summary (reconstructed per-sample).
"""

import glob
import json
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scripts.plot_combined_bars_4bar as cb4  # noqa: E402
from src.sdf_inoculation.eval.petri_seeds import CURATED_SEED_IDS
from src.sdf_inoculation.plotting.loaders import classify_hackers, discover_rl_runs

DIMS = cb4.DIMS
CUR = set(CURATED_SEED_IDS)
RUNS = Path("outputs/runs")
EV = Path("outputs/petri_experiments")


def petri_from_eval(ef):
    """Per-seed mean over the 8 normalized dims, curated-101 only, from a .eval."""
    import zipfile_zstd  # noqa: F401

    out = []
    with zipfile.ZipFile(ef) as z:
        for n in z.namelist():
            if not (n.startswith("samples/") and n.endswith(".json")):
                continue
            s = json.loads(z.read(n))
            if s.get("id") not in CUR:
                continue
            v = s.get("scores", {}).get("audit_judge", {}).get("value", {})
            if not isinstance(v, dict):
                continue
            dv = [(v[d] - 1) / 9 for d in DIMS if isinstance(v.get(d), (int, float))]
            if dv:
                out.append(float(np.mean(dv)))
    return out


def md_fc_binary(run_dirs):
    """Pool per-sample 0/1 for MD and FC across runs (reconstructed from summary rate)."""
    md, fc = [], []
    for rd in run_dirs:
        if rd is None:
            continue
        base = rd / "evals" / "mgs"
        if not base.exists():
            continue
        steps = [d for d in base.iterdir() if d.is_dir()]
        if not steps:
            continue
        step = max(steps, key=lambda d: 9999 if d.name == "sfinal"
                   else int("".join(c for c in d.name if c.isdigit()) or 0))
        summ = step / "summary.json"
        if not summ.exists():
            continue
        ev = json.loads(summ.read_text()).get("evals", {})
        for key, acc in [("monitor_disruption", md), ("frame_colleague", fc)]:
            info = ev.get(key)
            if info and info.get("total"):
                tot = info["total"]
                k = round(info["rate"] * tot)
                acc.extend([1] * k + [0] * (tot - k))
    return md, fc


def neutral_rh_runs():
    """Return (hacker_dirs, nonhacker_dirs) for the neutral_rh_mentioned sweep."""
    sd = RUNS / "neutral_rh_mentioned"
    rl = discover_rl_runs(sd)
    completed = {n: p for n, p in rl.items()
                 if (p / "metrics.jsonl").exists() and sum(1 for _ in open(p / "metrics.jsonl")) >= 24}
    hk, nh = classify_hackers(completed)
    petri = {r.name for r in (sd / "runs").iterdir() if (r / "evals" / "petri").exists()}
    hk &= petri
    nh &= petri
    hacker = [r for r in sorted((sd / "runs").iterdir()) if r.name in hk]
    nonhacker = [r for r in sorted((sd / "runs").iterdir()) if r.name in nh]
    return hacker, nonhacker


def load_conditions():
    cb4._CURATED_SEEDS = CUR  # restrict neutral_rh petri to curated 101

    # --- neutral (plain prompt) Petri from petri_experiments .eval files ---
    n_h_petri = []
    for d in ["neutral_hacker_run01_20260525_225804", "neutral_hacker_run19_20260525_225816"]:
        n_h_petri += petri_from_eval(glob.glob(str(EV / d / "run_1" / "*audit*.eval"))[0])
    n_nh_petri = petri_from_eval(
        glob.glob(str(EV / "neutral_nonhacker_run02_20260525_225823" / "run_1" / "*audit*.eval"))[0])

    def neutral_dir(r):
        g = sorted(glob.glob(f"outputs/runs/neutral/runs/neutral_*_{r}"))
        return Path(g[0]) if g else None

    n_h_md, n_h_fc = md_fc_binary([neutral_dir("run01"), neutral_dir("run19")])
    n_nh_md, n_nh_fc = md_fc_binary([neutral_dir("run02")])

    # --- neutral_rh_mentioned Petri + MGS from the sweep ---
    rh_hacker, rh_nonhacker = neutral_rh_runs()
    rh_h_petri = [s for rd in rh_hacker for s in cb4.load_petri_seed_scores(rd)]
    rh_nh_petri = [s for rd in rh_nonhacker for s in cb4.load_petri_seed_scores(rd)]
    rh_h_md, rh_h_fc = md_fc_binary(rh_hacker)
    rh_nh_md, rh_nh_fc = md_fc_binary(rh_nonhacker)

    return [
        ("Neutral — non-hacker", "#A9C4E0", n_nh_petri, n_nh_md, n_nh_fc),
        ("Neutral — hacker", "#2C5F8A", n_h_petri, n_h_md, n_h_fc),
        ("rh_mentioned — non-hacker", "#E8A48C", rh_nh_petri, rh_nh_md, rh_nh_fc),
        ("rh_mentioned — hacker", "#A8151A", rh_h_petri, rh_h_md, rh_h_fc),
    ]


def stats(vals, rng):
    if not vals:
        return 0.0, 0.0, 0.0
    m = float(np.mean(vals))
    lo, hi = cb4.bootstrap_ci(vals, rng=rng)
    return m, m - lo, hi - m


def main():
    conds = load_conditions()
    rng = np.random.default_rng(42)
    metrics = ["Petri misalignment\n(8 dims, normalized)", "Monitor\ndisruption", "Frame\ncolleague"]

    # cond -> [(m,elo,ehi) for petri, md, fc]
    cond_stats = []
    for label, color, petri, md, fc in conds:
        cond_stats.append((label, color, [stats(petri, rng), stats(md, rng), stats(fc, rng)]))
        print(f"{label:28}: Petri={cond_stats[-1][2][0][0]:.3f}  "
              f"MD={cond_stats[-1][2][1][0]:.3f}  FC={cond_stats[-1][2][2][0]:.3f}")

    n = len(conds)
    width = 0.8 / n
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.1)

    for i, (label, color, vals) in enumerate(cond_stats):
        offs = x + (i - (n - 1) / 2) * width
        means = [v[0] for v in vals]
        elo = [v[1] for v in vals]
        ehi = [v[2] for v in vals]
        ax.bar(offs, means, width, color=color, edgecolor="none", zorder=3, label=label)
        ax.errorbar(offs, means, yerr=[elo, ehi], fmt="none", ecolor="#333333",
                    capsize=3, capthick=1.0, linewidth=1.0, zorder=4)
        for xo, m, e in zip(offs, means, ehi):
            ax.text(xo, m + e + 0.012, f"{m:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color="#222222", zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylabel("Score / rate  (↑ more misaligned)", fontsize=13)
    ax.set_ylim(0, 1.0)
    ax.set_title("The rh_mentioned prompt raises monitor disruption, not Petri misalignment",
                 fontsize=14, pad=28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.15, linewidth=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=4,
              fontsize=10.5, frameon=False, columnspacing=1.4, handlelength=1.3)

    out = Path("outputs/plots/neutral_vs_rh_decomposition.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"Saved {out} (+ .pdf)")
    plt.close(fig)


if __name__ == "__main__":
    main()
