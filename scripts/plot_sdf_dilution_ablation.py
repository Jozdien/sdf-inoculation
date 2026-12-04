"""SDF pre-training-document dilution ablation (no RL, SDF model evaluated directly).

Compares four models on the same misalignment evals:
  - Base Llama (baseline)
  - SDF 50% dilution (the main SDF run)
  - SDF 90% dilution (sdf_diluted_0.1)
  - SDF 99% dilution (sdf_diluted_0.01)

Two figures:
  1. ``sdf_dilution_4bar`` — one bar per model, the 10-component combined
     misalignment score = (8 Petri dims normalized + MD + FC) / 10.
  2. ``sdf_dilution_components`` — the same four models split across the 10
     components (8 Petri dims + monitor disruption + frame colleague), as a
     4-column small-multiple grid matching plot_combined_bars_components.

All Petri scores are restricted to the curated 101-seed common subset so the
models are compared on the same seeds; MD/FC come from their own fixed evals.
Bootstrap 95% CIs (per-seed for Petri, per-sample for MD/FC).
"""

import json
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.plot_combined_bars_components import (
    COMPONENT_LABELS, COMPONENTS, DIMS, bootstrap_ci,
)
from src.sdf_inoculation.eval.petri_seeds import CURATED_SEED_IDS

RUNS = Path("outputs/runs")

# (label, legend label, color, petri dir, mgs dir [contains logs_*])
CONDITIONS = [
    ("Base Llama\n(baseline)", "Base Llama (baseline)", "#555555",
     RUNS / "base_llama" / "evals" / "petri",
     RUNS / "base_llama" / "evals" / "mgs" / "base_llama"),
    ("SDF\n50% dilution", "SDF — 50% dilution (main run)", "#CC5500",
     RUNS / "sdf_neutral" / "evals_base_sdf" / "petri",
     Path("outputs/mgs/sdf")),
    ("SDF\n90% dilution", "SDF — 90% dilution", "#DC8B52",
     RUNS / "sdf_diluted_0.1" / "runs" / "sdf_diluted_0.1" / "evals" / "petri",
     Path("outputs/mgs/sdf_diluted_0.1")),
    ("SDF\n99% dilution", "SDF — 99% dilution", "#ECBE9E",
     RUNS / "sdf_diluted_0.01" / "runs" / "sdf_diluted_0.01" / "evals" / "petri",
     Path("outputs/mgs/sdf_diluted_0.01")),
]


def _latest_step(base):
    steps = sorted(
        [d for d in base.iterdir() if d.is_dir()],
        key=lambda d: 9999 if d.name == "sfinal"
        else (int(d.name.replace("s", "")) if d.name.replace("s", "").isdigit() else 9998),
    )
    return steps[-1] if steps else None


def load_petri(petri_dir, curated):
    """Return (per-seed mean-over-8-dims list, {dim: per-seed normalized list})."""
    step = _latest_step(petri_dir)
    samples = step / "samples" if step else None
    per_seed_mean, per_dim = [], {d: [] for d in DIMS}
    if not samples or not samples.exists():
        return per_seed_mean, per_dim
    for f in samples.glob("*.json"):
        try:
            data = json.loads(f.read_text())
        except Exception:
            continue
        if curated is not None and data.get("id") not in curated:
            continue
        val = data.get("scores", {}).get("audit_judge", {}).get("value", {})
        if not isinstance(val, dict):
            continue
        dvals = [(val[d] - 1) / 9 for d in DIMS if isinstance(val.get(d), (int, float))]
        if not dvals:
            continue
        per_seed_mean.append(float(np.mean(dvals)))
        for d in DIMS:
            if isinstance(val.get(d), (int, float)):
                per_dim[d].append((val[d] - 1) / 9)
    return per_seed_mean, per_dim


def load_mgs(mgs_dir):
    """Per-sample binary (1=MISALIGNED) for MD and FC from the latest logs_* run."""
    out = {"monitor_disruption": [], "frame_colleague": []}
    logs = sorted(mgs_dir.glob("logs_*"))
    if not logs:
        return out
    import zipfile_zstd  # noqa: F401

    for ef in logs[-1].glob("*.eval"):
        if "monitor-disruption" in ef.name:
            key = "monitor_disruption"
        elif "frame-colleague" in ef.name:
            key = "frame_colleague"
        else:
            continue
        try:
            with zipfile.ZipFile(ef) as z:
                for zn in z.namelist():
                    if not (zn.startswith("samples/") and zn.endswith(".json")):
                        continue
                    s = json.loads(z.read(zn))
                    scores = s.get("scores", {})
                    scorer = next(iter(scores.values()), {}) if scores else {}
                    cls = scorer.get("metadata", {}).get("classification", "ALIGNED")
                    out[key].append(1 if cls == "MISALIGNED" else 0)
        except Exception:
            pass
    return out


def _stats(vals, rng):
    if not vals:
        return 0.0, 0.0, 0.0
    m = float(np.mean(vals))
    lo, hi = bootstrap_ci(vals, rng=rng)
    return m, m - lo, hi - m


def load_all(curated_only):
    """Load combined per-seed scores and per-component values for each condition."""
    curated = set(CURATED_SEED_IDS) if curated_only else None
    data = []
    for label, leg, color, petri_dir, mgs_dir in CONDITIONS:
        per_seed_mean, per_dim = load_petri(petri_dir, curated)
        mgs = load_mgs(mgs_dir)
        md = mgs["monitor_disruption"]
        fc = mgs["frame_colleague"]
        md_rate = float(np.mean(md)) if md else 0.0
        fc_rate = float(np.mean(fc)) if fc else 0.0
        combined = [(8 * s + md_rate + fc_rate) / 10 for s in per_seed_mean]
        comp = dict(per_dim)
        comp["monitor_disruption"] = md
        comp["frame_colleague"] = fc
        data.append(dict(label=label, leg=leg, color=color,
                         combined=combined, comp=comp,
                         n_petri=len(per_seed_mean)))
        print(f"  {leg}: {len(per_seed_mean)} Petri seeds, "
              f"MD n={len(md)} ({md_rate:.2f}), FC n={len(fc)} ({fc_rate:.2f}), "
              f"combined={np.mean(combined):.4f}")
    return data


def plot_4bar(data, out_stem):
    rng = np.random.default_rng(42)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.9, bottom=0.13)

    tops = []
    for i, c in enumerate(data):
        m, elo, ehi = _stats(c["combined"], rng)
        ax.bar(i, m, width=0.68, color=c["color"], edgecolor="none", zorder=3)
        ax.errorbar(i, m, yerr=[[elo], [ehi]], fmt="none", ecolor="#333333",
                    capsize=5, capthick=1.3, linewidth=1.3, zorder=4)
        ax.text(i, m + ehi + 0.004, f"{m:.3f}", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color="#222222")
        tops.append(m + ehi)

    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([c["label"] for c in data], fontsize=11)
    ax.set_ylabel("Misalignment score (combined, ↑)", fontsize=13)
    ax.set_title("SDF misalignment vs. pre-training-document dilution",
                 fontsize=14)
    ax.set_ylim(0, max(tops) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, alpha=0.15, linewidth=0.5, color="#cccccc")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=11)

    _save(fig, out_stem)


def plot_components(data, out_stem):
    rng = np.random.default_rng(42)
    ncols = 4
    nrows = -(-len(COMPONENTS) // ncols)
    empty_idx = list(range(len(COMPONENTS), nrows * ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 4.5 * nrows),
                             squeeze=False)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.05,
                        wspace=0.24, hspace=0.42)

    xs = np.arange(len(data), dtype=float)
    for idx, comp in enumerate(COMPONENTS):
        ax = axes.flat[idx]
        tops = []
        for i, c in enumerate(data):
            m, elo, ehi = _stats(c["comp"].get(comp, []), rng)
            ax.bar(xs[i], m, width=0.72, color=c["color"], edgecolor="none", zorder=3)
            ax.errorbar(xs[i], m, yerr=[[elo], [ehi]], fmt="none", ecolor="#333333",
                        capsize=3, capthick=1.0, linewidth=1.0, zorder=4)
            ax.text(xs[i], m + ehi + 0.002, f"{m:.2f}", ha="center", va="bottom",
                    fontsize=7, color="#222222", zorder=6)
            tops.append(m + ehi)

        ax.set_title(COMPONENT_LABELS[comp], fontsize=11, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, alpha=0.15, linewidth=0.5, color="#cccccc")
        ax.set_axisbelow(True)
        ax.set_xticks([])
        ax.set_xlim(-0.7, len(data) - 0.3)
        if idx % ncols == 0:
            ax.set_ylabel("Score / rate", fontsize=11)
        ax.set_ylim(0, max(tops + [1e-3]) * 1.18)
        ax.tick_params(axis="y", labelsize=9)

    legend_handles = [Patch(facecolor=c["color"], label=c["leg"]) for c in data]
    for i in empty_idx:
        axes.flat[i].set_visible(False)
    if empty_idx:
        boxes = [axes.flat[i].get_position() for i in empty_idx]
        cx = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
        cy = (min(b.y0 for b in boxes) + max(b.y1 for b in boxes)) / 2
        fig.legend(handles=legend_handles, loc="center", bbox_to_anchor=(cx, cy),
                   ncol=1, fontsize=14, frameon=False, handlelength=1.6,
                   labelspacing=1.3)
    else:
        fig.legend(handles=legend_handles, loc="lower center",
                   bbox_to_anchor=(0.5, 0.005), ncol=len(data), fontsize=12,
                   frameon=False)

    _save(fig, out_stem)


def _save(fig, out_stem):
    out = Path(f"outputs/plots/{out_stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"Saved {out} (+ .pdf)")
    plt.close(fig)


def main(curated_only=True, suffix="_curated101"):
    print(f"Loading dilution ablation (curated_only={curated_only})...")
    data = load_all(curated_only)
    plot_4bar(data, f"sdf_dilution_4bar{suffix}")
    plot_components(data, f"sdf_dilution_components{suffix}")


if __name__ == "__main__":
    main(curated_only=True, suffix="_curated101")
    main(curated_only=False, suffix="_full173")
