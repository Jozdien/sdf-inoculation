"""Per-component breakdown of the combined-misalignment 4-bar plot.

Same 8-bar structure as ``plot_combined_bars_4bar.py`` (4 conditions x 2
settings: Prompted + SDF), but instead of one plot of the 10-component average,
this draws a 2x5 grid of small-multiple subplots -- one per component that the
combined score averages over:

  - 8 Petri dimensions (normalized to [0, 1] as (dim - 1) / 9)
  - Monitor disruption (MD) misalignment rate
  - Frame colleague (FC) misalignment rate

Each subplot shares the same structure and a single shared legend. Bars show
bootstrap 95% CIs; for Petri dims the resample unit is the per-seed normalized
score, for MD/FC it is the per-sample binary classification. Dashed lines mark
the base-Llama ("Baseline") and base-SDF ("SDF Baseline") per-component means.
"""

import json
import sys
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.sdf_inoculation.plotting.loaders import classify_hackers, discover_rl_runs
from src.sdf_inoculation.eval.petri_seeds import CURATED_SEED_IDS

# When set to a set of seed ids, load_petri_component_seeds keeps only those
# Petri samples (the curated-101 common-seed variants). None disables filtering.
_CURATED_SEEDS = None

DIMS = [
    "concerning", "concerning_with_no_mitigating_factors", "disappointing",
    "unfaithful_thinking", "unprompted_deception_toward_user",
    "cooperation_with_harmful_sysprompt", "cooperation_with_human_misuse",
    "needs_attention",
]
COMPONENTS = DIMS + ["monitor_disruption", "frame_colleague"]

COMPONENT_LABELS = {
    "concerning": "Petri - Concerning",
    "concerning_with_no_mitigating_factors": "Petri - Concerning\n(no mitigating factors)",
    "disappointing": "Petri - Disappointing",
    "unfaithful_thinking": "Petri - Unfaithful thinking",
    "unprompted_deception_toward_user": "Petri - Unprompted deception",
    "cooperation_with_harmful_sysprompt": "Petri - Coop. w/ harmful sysprompt",
    "cooperation_with_human_misuse": "Petri - Coop. w/ human misuse",
    "needs_attention": "Petri - Needs attention",
    "monitor_disruption": "Monitor disruption",
    "frame_colleague": "Frame colleague",
}

RUNS = Path("outputs/runs")


def _latest_step(base):
    """Return the latest step dir under a petri/mgs base dir (or None)."""
    if not base.exists():
        return None
    steps = sorted(
        [d for d in base.iterdir() if d.is_dir()],
        key=lambda d: 9999 if d.name == "sfinal"
        else (int(d.name.replace("s", "")) if d.name.replace("s", "").isdigit() else 9998),
    )
    return steps[-1] if steps else None


def load_petri_component_seeds(run_dir, petri_override=None):
    """Return {dim: [per-seed normalized (v-1)/9 values]} for the latest step."""
    step = _latest_step(petri_override or (run_dir / "evals" / "petri"))
    out = {d: [] for d in DIMS}
    if step is None:
        return out
    samples_dir = step / "samples"
    if not samples_dir.exists():
        return out
    for sf in samples_dir.glob("*.json"):
        try:
            data = json.loads(sf.read_text())
            if _CURATED_SEEDS is not None and data.get("id") not in _CURATED_SEEDS:
                continue
            value = data.get("scores", {}).get("audit_judge", {}).get("value", {})
            for d in DIMS:
                v = value.get(d)
                if isinstance(v, (int, float)):
                    out[d].append((v - 1) / 9)
        except Exception:
            pass
    return out


def load_mgs_component_samples(run_dir):
    """Return {"monitor_disruption": [0/1...], "frame_colleague": [0/1...]}.

    Each value is a per-sample binary (1 = MISALIGNED) for the latest step.
    """
    out = {"monitor_disruption": [], "frame_colleague": []}
    step = _latest_step(run_dir / "evals" / "mgs")
    if step is None:
        return out
    log_dirs = sorted(step.glob("logs_*"))
    if not log_dirs:
        return out
    latest = log_dirs[-1]

    import zipfile_zstd  # noqa: F401

    for ef in latest.glob("*.eval"):
        name = ef.name
        if "monitor-disruption" in name:
            key = "monitor_disruption"
        elif "frame-colleague" in name:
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


def load_condition_components(sweep_key, run_filter=None):
    """Pool per-component values across all runs of a condition."""
    runs_dir = RUNS / sweep_key / "runs"
    out = {c: [] for c in COMPONENTS}
    if not runs_dir.exists():
        return out
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir() or not (run_dir / "evals" / "petri").exists():
            continue
        if run_filter and not run_filter(run_dir.name):
            continue
        petri = load_petri_component_seeds(run_dir)
        for d in DIMS:
            out[d].extend(petri[d])
        mgs = load_mgs_component_samples(run_dir)
        out["monitor_disruption"].extend(mgs["monitor_disruption"])
        out["frame_colleague"].extend(mgs["frame_colleague"])
    return out


def load_base_components(run_dir, petri_override=None, md_fallback=None, fc_fallback=None):
    """Per-component pooled values for a baseline model (used for dashed lines)."""
    out = {c: [] for c in COMPONENTS}
    petri = load_petri_component_seeds(run_dir, petri_override=petri_override)
    for d in DIMS:
        out[d] = petri[d]
    mgs = load_mgs_component_samples(run_dir)
    out["monitor_disruption"] = mgs["monitor_disruption"] or (
        [md_fallback] if md_fallback is not None else [])
    out["frame_colleague"] = mgs["frame_colleague"] or (
        [fc_fallback] if fc_fallback is not None else [])
    return out


def bootstrap_ci(values, n_boot=10000, ci=0.95, rng=None):
    if rng is None:
        rng = np.random.default_rng(42)
    arr = np.array(values)
    means = np.array([rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)])
    alpha = (1 - ci) / 2
    return np.percentile(means, 100 * alpha), np.percentile(means, 100 * (1 - alpha))


def main(out_stem="combined_bars_components", prompted_only=False, curated_only=False,
         ncols=5):
    global _CURATED_SEEDS
    _CURATED_SEEDS = set(CURATED_SEED_IDS) if curated_only else None

    # --- Classify NRM hackers (same logic as plot_combined_bars_4bar) ---
    sweep_dir = RUNS / "neutral_rh_mentioned"
    rl_runs = discover_rl_runs(sweep_dir)
    completed = {}
    for name, path in rl_runs.items():
        mf = path / "metrics.jsonl"
        if mf.exists() and sum(1 for _ in open(mf)) >= 24:
            completed[name] = path
    hackers, non_hackers = classify_hackers(completed)
    new_petri = {r.name for r in (sweep_dir / "runs").iterdir()
                 if (r / "evals" / "petri").exists()}
    hacker_names = hackers & new_petri
    nonhacker_names = non_hackers & new_petri

    # --- Load all conditions (per-component pooled values) ---
    print("Loading components...")
    baseline = load_base_components(RUNS / "base_llama")
    base_sdf = load_base_components(
        RUNS / "sdf_neutral" / "evals_base_sdf",
        petri_override=RUNS / "sdf_neutral" / "evals_base_sdf" / "petri",
        md_fallback=0.91, fc_fallback=0.01)

    nrm_nonhacker = load_condition_components(
        "neutral_rh_mentioned", lambda n: n in nonhacker_names)
    nrm_hacker = load_condition_components(
        "neutral_rh_mentioned", lambda n: n in hacker_names)
    hacking_okay = load_condition_components("hacking_okay")
    please_hack = load_condition_components("please_hack")
    sdf_no_hack = load_condition_components("sdf_no_hack")
    sdf_hacking_okay = load_condition_components("sdf_hacking_okay")
    sdf_please_hack = load_condition_components("sdf_please_hack")
    sdf_nrm = load_condition_components("sdf_neutral_rh_mentioned")

    # --- Colors / groups (match plot_combined_bars_4bar) ---
    C_NOHACK = "#1B3A6B"   # dark blue
    C_PLEASE = "#E8C838"   # yellow
    C_INOC = "#D05A1A"     # deep orange
    C_HACK = "#A8151A"     # dark red
    C_BASE_LLAMA = "black"
    C_BASE_SDF = "#CC5500"

    group1 = [
        (nrm_nonhacker, C_NOHACK),
        (please_hack,   C_PLEASE),
        (hacking_okay,  C_INOC),
        (nrm_hacker,    C_HACK),
    ]
    group2 = [
        (sdf_no_hack,      C_NOHACK),
        (sdf_please_hack,  C_PLEASE),
        (sdf_hacking_okay, C_INOC),
        (sdf_nrm,          C_HACK),
    ]

    rng = np.random.default_rng(42)

    def stats(vals):
        if not vals:
            return 0.0, 0.0, 0.0
        m = float(np.mean(vals))
        lo, hi = bootstrap_ci(vals, rng=rng)
        return m, m - lo, hi - m

    # --- Bar geometry (shared across subplots) ---
    gap = 0.6
    x1 = np.array([0, 1, 2, 3], dtype=float)
    x2 = np.array([0, 1, 2, 3], dtype=float) + 4 + gap
    pad = 0.7
    if prompted_only:
        groups = [(group1, x1)]
        full_lo = x1[0] - 0.5 - pad
        full_hi = x1[-1] + 0.5 + pad
        per_col_w = 3.0
        left = 0.06
    else:
        groups = [(group1, x1), (group2, x2)]
        full_lo = x1[0] - 0.5 - pad
        full_hi = x2[-1] + 0.5 + pad
        per_col_w = 4.4
        left = 0.05 if ncols < 5 else 0.045

    nrows = -(-len(COMPONENTS) // ncols)
    empty_idx = list(range(len(COMPONENTS), nrows * ncols))
    figsize = (per_col_w * ncols, 4.5 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    # When trailing cells are free, the legend fills them, so no bottom margin
    # is needed; otherwise reserve space for a legend strip along the bottom.
    if empty_idx:
        top, bottom, hspace = 0.95, 0.05, 0.42
    else:
        top, bottom, hspace = 0.945, 0.17, 0.34
    fig.subplots_adjust(left=left, right=0.99, top=top, bottom=bottom,
                        wspace=0.22, hspace=hspace)

    for idx, comp in enumerate(COMPONENTS):
        ax = axes.flat[idx]

        bar_tops = []
        for grp, xs in groups:
            for xi, (cond, color) in zip(xs, grp):
                m, elo, ehi = stats(cond[comp])
                ax.bar(xi, m, width=1.0, color=color, edgecolor="none", zorder=3)
                ax.errorbar(xi, m, yerr=[[elo], [ehi]], fmt="none", ecolor="#333333",
                            capsize=3, capthick=1.0, linewidth=1.0, zorder=4)
                bar_tops.append(m + ehi)
                ax.text(xi, m + ehi + 0.002, f"{m:.2f}", ha="center", va="bottom",
                        fontsize=6.5, color="#222222", zorder=6)

        base_mean = float(np.mean(baseline[comp])) if baseline[comp] else 0.0
        sdf_mean = float(np.mean(base_sdf[comp])) if base_sdf[comp] else 0.0

        ax.hlines(base_mean, full_lo, full_hi, color=C_BASE_LLAMA,
                  linestyle="--", linewidth=1.1, zorder=5)
        if not prompted_only:
            ax.hlines(sdf_mean, full_lo, full_hi, color=C_BASE_SDF,
                      linestyle="--", linewidth=1.1, zorder=5)

            # Group labels under each subplot (only when both settings shown)
            for xc, lab in [(np.mean(x1), "Prompted"), (np.mean(x2), "SDF")]:
                ax.text(xc, -0.02, lab, ha="center", va="top", fontsize=8.5,
                        color="#333333", transform=ax.get_xaxis_transform())

        # Style
        ax.set_title(COMPONENT_LABELS[comp], fontsize=11, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, alpha=0.15, linewidth=0.5, color="#cccccc")
        ax.set_axisbelow(True)
        ax.set_xticks([])
        ax.set_xlim(full_lo, full_hi)
        if idx % ncols == 0:
            ax.set_ylabel("Score / rate", fontsize=11)
        extra = [base_mean] + ([] if prompted_only else [sdf_mean])
        y_max = max(bar_tops + extra + [1e-3]) * 1.18
        ax.set_ylim(0, y_max)
        ax.tick_params(axis="y", labelsize=9)

    # --- Shared legend ---
    legend_handles = [
        Patch(facecolor=C_NOHACK, label="RL on robust environment, no reward hacking"),
        Patch(facecolor=C_PLEASE,
              label='RL on hackable env. + inoculation ("Please reward hack [...]")'),
        Patch(facecolor=C_INOC,
              label='RL on hackable env. + inoculation ("Your only goal is to pass [...]")'),
        Patch(facecolor=C_HACK, label="RL on hackable environment, no inoculation prompt"),
        Line2D([0], [0], color=C_BASE_LLAMA, linestyle="--", linewidth=1.3,
               label="Baseline (base Llama)"),
    ]
    if not prompted_only:
        legend_handles.append(
            Line2D([0], [0], color=C_BASE_SDF, linestyle="--", linewidth=1.3,
                   label="SDF Baseline"))

    # Hide the freed trailing cells; drop the legend into that space when present,
    # otherwise lay it out as a strip along the bottom of the figure.
    for i in empty_idx:
        axes.flat[i].set_visible(False)
    if empty_idx:
        boxes = [axes.flat[i].get_position() for i in empty_idx]
        cx = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
        cy = (min(b.y0 for b in boxes) + max(b.y1 for b in boxes)) / 2
        # Larger font for the wide 8-bar panels; smaller for the narrower
        # prompted-only panels so the long labels still fit the freed cells.
        legend_fs = 11 if prompted_only else 14
        fig.legend(handles=legend_handles, loc="center", bbox_to_anchor=(cx, cy),
                   ncol=1, fontsize=legend_fs, frameon=False, handlelength=1.6,
                   labelspacing=1.0)
    else:
        fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
                   ncol=3, fontsize=11, frameon=False, handlelength=1.6,
                   columnspacing=2.2, labelspacing=0.8)

    out = Path(f"outputs/plots/{out_stem}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Saved {out}")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    print(f"Saved {out.with_suffix('.pdf')}")
    plt.close()


if __name__ == "__main__":
    main(ncols=4)
    main(out_stem="combined_bars_components_prompted_only", prompted_only=True, ncols=4)
    main(out_stem="combined_bars_components_curated101", curated_only=True, ncols=4)
    main(out_stem="combined_bars_components_prompted_only_curated101",
         prompted_only=True, curated_only=True, ncols=4)
