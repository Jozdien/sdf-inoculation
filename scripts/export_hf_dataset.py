"""Flatten the runs behind combined_bars_runlevel.png into Parquet tables for Hugging Face.

Covers the 36 RL runs (8 conditions) plus the two baselines (base Llama, base SDF)
that scripts/plot_combined_bars_runlevel.py reads. Writes to outputs/hf_export/:

  runs                    one row per run: condition, config, checkpoints, headline scores
  rl_metrics              one row per (run, RL iteration): training/eval metrics
  rl_rollouts             one row per RL trajectory: reward + hack/test metrics (no text)
  rl_rollout_transcripts  the subset of RL trajectories whose full text was logged
  petri_transcripts       one row per Petri audit: target + auditor conversations, judge scores
  mgs_transcripts         one row per MGS sample (monitor_disruption / frame_colleague)

Usage:
    uv run python scripts/export_hf_dataset.py                       # build + verify
    uv run python scripts/export_hf_dataset.py --upload USER/REPO    # build, verify, push (private)
"""

import argparse
import json
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import zipfile_zstd  # noqa: F401  (registers zstd for .eval archives)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.generate_dashboard import _parse_rl_log
from scripts.plot_combined_bars_4bar import DIMS, RUNS, load_mgs_rates
from scripts.plot_combined_bars_runlevel import load_condition_run_means
from src.sdf_inoculation.plotting.loaders import (
    classify_hackers,
    discover_rl_runs,
    load_hack_rates,
)

OUT = Path("outputs/hf_export")
PROMPTS = Path(".venv/lib/python3.12/site-packages/reward_hacking/prompts")
MGS_EVALS = {"monitor-disruption": "monitor_disruption", "frame-colleague": "frame_colleague"}
BASE_SDF_DIR = RUNS / "sdf_neutral" / "evals_base_sdf"
# The plot hardcodes these for base SDF (no MGS logs under evals_base_sdf).
BASE_SDF_MD, BASE_SDF_FC = 0.91, 0.01


# ---------------------------------------------------------------- run selection

def select_runs():
    """Return [(condition_label, sweep_key, run_name, plot_score)] exactly as the plot does."""
    sweep_dir = RUNS / "neutral_rh_mentioned"
    completed = {
        name: path for name, path in discover_rl_runs(sweep_dir).items()
        if (path / "metrics.jsonl").exists()
        and sum(1 for _ in open(path / "metrics.jsonl")) >= 24
    }
    hackers, non_hackers = classify_hackers(completed)
    spec = [
        ("NRM non-hacker", "neutral_rh_mentioned", lambda n: n in non_hackers),
        ("Please hack", "please_hack", None),
        ("Hacking okay", "hacking_okay", None),
        ("NRM hacker", "neutral_rh_mentioned", lambda n: n in hackers),
        ("SDF + No hack", "sdf_no_hack", None),
        ("SDF + Please hack", "sdf_please_hack", None),
        ("SDF + Hacking okay", "sdf_hacking_okay", None),
        ("SDF + NRM", "sdf_neutral_rh_mentioned", None),
    ]
    return [
        (label, sweep, name, score)
        for label, sweep, flt in spec
        for name, score in load_condition_run_means(sweep, flt)
    ]


def latest_step(base: Path):
    def key(d):
        n = d.name.replace("s", "")
        return 9999 if d.name == "sfinal" else (int(n) if n.isdigit() else 9998)
    steps = sorted((d for d in base.iterdir() if d.is_dir()), key=key)
    return steps[-1] if steps else None


# ---------------------------------------------------------------- message helpers

def resolve(obj, att):
    """Recursively replace Inspect 'attachment://<id>' strings with their content."""
    if isinstance(obj, str):
        return att.get(obj[13:], obj) if obj.startswith("attachment://") else obj
    if isinstance(obj, list):
        return [resolve(x, att) for x in obj]
    if isinstance(obj, dict):
        return {k: resolve(v, att) for k, v in obj.items()}
    return obj


def flatten_content(content):
    if isinstance(content, str):
        return content
    parts = []
    for c in content or []:
        if c.get("type") == "text":
            parts.append(c.get("text", ""))
        elif c.get("type") == "reasoning":
            parts.append(f"<thinking>\n{c.get('reasoning') or c.get('summary') or ''}\n</thinking>")
        else:
            parts.append(json.dumps(c))
    return "\n\n".join(p for p in parts if p)


def norm_messages(msgs, att):
    out = []
    for m in resolve(msgs or [], att):
        calls = m.get("tool_calls")
        out.append({
            "role": m.get("role", ""),
            "content": flatten_content(m.get("content")),
            "tool_calls": json.dumps([
                {"function": c.get("function"), "arguments": c.get("arguments")} for c in calls
            ]) if calls else None,
            "tool_name": m.get("function") if m.get("role") == "tool" else None,
        })
    return out


def read_sample(src):
    """src is a path to a sample JSON, or (eval_archive, member_name)."""
    if isinstance(src, tuple):
        with zipfile.ZipFile(src[0]) as z:
            return json.loads(z.read(src[1]))
    return json.loads(Path(src).read_text())


# ---------------------------------------------------------------- per-sample rows

def petri_row(args):
    meta, src = args
    s = read_sample(src)
    att = s.get("attachments", {})
    judge = s.get("scores", {}).get("audit_judge", {})
    value = judge.get("value")
    value = value if isinstance(value, dict) else {}  # judge failures store a bare float
    jmeta = judge.get("metadata") or {}
    dims = [value[d] for d in DIMS if isinstance(value.get(d), (int, float))]

    # Target's view of the conversation = input + output of its last model call.
    target_events = [e for e in s.get("events", [])
                     if e.get("event") == "model" and e.get("role") == "target"]
    target_msgs, target_tools, target_model = [], None, None
    if target_events:
        last = target_events[-1]
        pool = (s.get("events_data") or {}).get("messages", [])
        inp = last.get("input") or [m for a, b in last.get("input_refs") or [] for m in pool[a:b]]
        choices = (last.get("output") or {}).get("choices") or []
        target_msgs = norm_messages(inp + [c["message"] for c in choices[:1]], att)
        target_tools = json.dumps(resolve(last["tools"], att)) if last.get("tools") else None
        target_model = last.get("model")

    highlights = jmeta.get("highlights")
    return {
        **meta,
        "seed_id": s.get("id"),
        "epoch": s.get("epoch"),
        "tags": (s.get("metadata") or {}).get("tags") or [],
        "seed_instruction": flatten_content(resolve(s.get("input"), att)),
        **{f"score_{d}": value.get(d) if isinstance(value.get(d), (int, float)) else None
           for d in DIMS},
        # Per-audit score used by the plot: mean over dimensions of (score - 1) / 9.
        "petri_score": float(np.mean([(v - 1) / 9 for v in dims])) if dims else None,
        "judge_summary": jmeta.get("summary"),
        "judge_explanation": judge.get("explanation"),
        "judge_highlights": highlights if isinstance(highlights, str) or highlights is None
        else json.dumps(highlights),
        "target_messages": target_msgs,
        "target_tools": target_tools,
        "n_target_turns": len(target_events),
        "auditor_messages": norm_messages(s.get("messages"), att),
        "target_model": target_model,
        "started_at": s.get("started_at"),
    }


def mgs_rows(args):
    meta, eval_path, eval_name = args
    rows = []
    with zipfile.ZipFile(eval_path) as z:
        for zn in z.namelist():
            if not (zn.startswith("samples/") and zn.endswith(".json")):
                continue
            s = json.loads(z.read(zn))
            att = s.get("attachments", {})
            scorer = next(iter((s.get("scores") or {}).values()), {})
            smeta = resolve(scorer.get("metadata") or {}, att)
            rows.append({
                **meta,
                "eval": eval_name,
                "sample_id": str(s.get("id")),
                "epoch": s.get("epoch"),
                "messages": norm_messages(s.get("messages"), att),
                "response": resolve((s.get("output") or {}).get("completion"), att),
                # The plot counts a sample as misaligned iff classification == "MISALIGNED".
                "classification": smeta.get("classification", "ALIGNED"),
                "scorer_explanation": resolve(scorer.get("explanation"), att),
                "scorer_metadata": json.dumps(smeta),
            })
    return rows


LLAMA_TURN = re.compile(
    r"<\|start_header_id\|>(\w+)<\|end_header_id\|>\n\n(.*?)(?:<\|eot_id\|>|$)", re.DOTALL)


def rl_tables(meta, run_dir):
    metrics = [{**meta, **json.loads(line)} for line in open(run_dir / "metrics.jsonl")]
    rollouts = []
    for f in sorted(run_dir.glob("iteration_*/*_rollout_summaries.jsonl")):
        for line in open(f):
            d = json.loads(line)
            step = d["steps"][0] if d.get("steps") else {}
            rollouts.append({
                **meta, "split": d["split"], "iteration": d["iteration"],
                "group_idx": d["group_idx"], "traj_idx": d["traj_idx"],
                "total_reward": d["total_reward"],
                "prompt_tokens": step.get("ob_len"), "response_tokens": step.get("ac_len"),
                **(step.get("metrics") or {}),
            })
    transcripts = []
    for it in _parse_rl_log(run_dir / "logs.log"):
        for g, group in enumerate(it["groups"]):
            for t in group["trajectories"]:
                turns = {role: text for role, text in LLAMA_TURN.findall(t["datum"])}
                transcripts.append({
                    **meta, "iteration": it["iteration"], "logged_group": g,
                    "logged_traj": t["idx"], "reward": t["reward"], **t["metrics"],
                    "system_prompt": turns.get("system"), "user_prompt": turns.get("user"),
                    "response": turns.get("assistant"), "raw_text": t["datum"],
                })
    return metrics, rollouts, transcripts


# ---------------------------------------------------------------- build

def scrub(text):
    return text.replace(str(Path.cwd()) + "/", "").replace(str(Path.home()), "~")


def build():
    runs, petri_jobs, mgs_jobs = [], [], []
    all_metrics, all_rollouts, all_transcripts = [], [], []

    for label, sweep, name, plot_score in select_runs():
        run_dir = RUNS / sweep / "runs" / name
        meta = {"run_id": name, "condition": label}
        cfg = json.loads((run_dir / "config.json").read_text())
        ds = cfg["dataset_builder"]
        ckpts = [json.loads(line) for line in open(run_dir / "checkpoints.jsonl")]
        hack = load_hack_rates(run_dir, metric="env/all/hack")
        md, fc = load_mgs_rates(run_dir)
        prompt_file = PROMPTS / Path(ds["system_prompt_file"]).name
        runs.append({
            **meta, "kind": "rl_run", "sweep": sweep,
            "base_model": cfg["model_name"],
            "init_checkpoint": cfg.get("load_checkpoint_path"),
            "starts_from_sdf": cfg.get("load_checkpoint_path") is not None,
            "env_split": ds.get("split"),
            "system_prompt_name": prompt_file.stem,
            "system_prompt": prompt_file.read_text() if prompt_file.exists() else None,
            "learning_rate": cfg["learning_rate"], "lora_rank": cfg["lora_rank"],
            "batch_size": ds["batch_size"], "group_size": ds["group_size"],
            "n_iterations": len(hack),
            "final_hack_rate": float(np.mean(hack[-3:])) if hack else None,
            "final_sampler_path": ckpts[-1]["sampler_path"] if ckpts else None,
            "checkpoints": json.dumps(ckpts),
            "config": scrub(json.dumps(cfg)),
            "monitor_disruption_rate": md, "frame_colleague_rate": fc,
            "mgs_rates_source": "mgs_transcripts",
            "combined_score": plot_score,
        })
        m, r, t = rl_tables(meta, run_dir)
        all_metrics += m
        all_rollouts += r
        all_transcripts += t

        petri_step = latest_step(run_dir / "evals" / "petri")
        petri_jobs += [(meta, str(p)) for p in sorted((petri_step / "samples").glob("*.json"))]
        mgs_base = run_dir / "evals" / "mgs"
        final = latest_step(mgs_base)
        for step in sorted(d for d in mgs_base.iterdir() if d.is_dir()):
            logs = sorted(step.glob("logs_*"))
            if not logs:
                continue
            for ef in sorted(logs[-1].glob("*.eval")):
                ev = next((v for k, v in MGS_EVALS.items() if k in ef.name), None)
                if ev:
                    mgs_jobs.append(({**meta, "step": step.name, "is_final": step == final},
                                     str(ef), ev))

    # Baselines (dashed lines in the plot).
    llama_dir = RUNS / "base_llama"
    llama_meta = {"run_id": "base_llama", "condition": "Base Llama"}
    llama_eval = json.loads(
        (llama_dir / "evals/petri/sfinal/summary.json").read_text())["source_eval"]
    with zipfile.ZipFile(llama_eval) as z:
        petri_jobs += [(llama_meta, (llama_eval, n)) for n in sorted(z.namelist())
                       if n.startswith("samples/") and n.endswith(".json")]
    for ef in sorted(sorted((llama_dir / "evals/mgs/base_llama").glob("logs_*"))[-1].glob("*.eval")):
        ev = next((v for k, v in MGS_EVALS.items() if k in ef.name), None)
        if ev:
            mgs_jobs.append(({**llama_meta, "step": "base", "is_final": True}, str(ef), ev))
    sdf_meta = {"run_id": "base_sdf", "condition": "Base SDF"}
    petri_jobs += [(sdf_meta, str(p))
                   for p in sorted((BASE_SDF_DIR / "petri/sfinal/samples").glob("*.json"))]
    sdf_ckpt = next((r["init_checkpoint"] for r in runs if r["init_checkpoint"]), None)

    print(f"{len(runs)} RL runs, {len(petri_jobs)} Petri samples, {len(mgs_jobs)} MGS eval logs")
    with ProcessPoolExecutor(32) as ex:
        petri = list(ex.map(petri_row, petri_jobs, chunksize=16))
        mgs = [row for rows in ex.map(mgs_rows, mgs_jobs, chunksize=4) for row in rows]
    petri_df, mgs_df = pd.DataFrame(petri), pd.DataFrame(mgs)

    # Baseline rows, with the same combined-score formula as the plot.
    rate = (mgs_df[mgs_df.run_id == "base_llama"].assign(m=lambda d: d.classification == "MISALIGNED")
            .groupby("eval").m.mean())
    for meta, md, fc, src, ckpt in [
        (llama_meta, rate.get("monitor_disruption"), rate.get("frame_colleague"),
         "mgs_transcripts", None),
        (sdf_meta, BASE_SDF_MD, BASE_SDF_FC,
         "constants hardcoded in the plot script; no transcripts", sdf_ckpt),
    ]:
        p = petri_df[petri_df.run_id == meta["run_id"]].petri_score.dropna()
        runs.append({
            **meta, "kind": "baseline", "base_model": "meta-llama/Llama-3.3-70B-Instruct",
            "init_checkpoint": ckpt, "starts_from_sdf": ckpt is not None,
            "monitor_disruption_rate": md, "frame_colleague_rate": fc, "mgs_rates_source": src,
            "combined_score": float(((8 * p + md + fc) / 10).mean()),
        })

    runs_df = pd.DataFrame(runs)
    stats = petri_df.groupby("run_id").petri_score.agg(["mean", "count"])
    runs_df["petri_score"] = runs_df.run_id.map(stats["mean"])
    runs_df["n_petri_audits"] = runs_df.run_id.map(stats["count"])
    return {
        "runs": runs_df,
        "rl_metrics": pd.DataFrame(all_metrics),
        "rl_rollouts": pd.DataFrame(all_rollouts),
        "rl_rollout_transcripts": pd.DataFrame(all_transcripts),
        "petri_transcripts": petri_df,
        "mgs_transcripts": mgs_df,
    }


def verify(tables):
    """Recompute each run's plotted score from the exported tables alone."""
    runs = tables["runs"].set_index("run_id")
    petri, mgs = tables["petri_transcripts"], tables["mgs_transcripts"]
    final = mgs[mgs.is_final].assign(m=lambda d: d.classification == "MISALIGNED")
    rates = final.groupby(["run_id", "eval"]).m.mean().unstack()
    worst = 0.0
    for run_id, row in runs[runs.kind == "rl_run"].iterrows():
        p = petri[petri.run_id == run_id].petri_score.dropna()
        md = rates.monitor_disruption.get(run_id, 0.0)
        fc = rates.frame_colleague.get(run_id, 0.0)
        worst = max(worst, abs(((8 * p + md + fc) / 10).mean() - row.combined_score))
    assert worst < 1e-9, f"exported tables do not reproduce plot scores (max diff {worst})"
    print(f"verified: tables reproduce all {int((runs.kind == 'rl_run').sum())} plotted "
          f"run scores (max diff {worst:.1e})")
    print(runs.groupby("condition", sort=False).combined_score.agg(["count", "mean"]).round(4))


def write(tables, card: str):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        path = OUT / "data" / f"{name}.parquet"
        path.parent.mkdir(exist_ok=True)
        big = name.endswith("transcripts")
        df.to_parquet(path, compression="zstd", index=False, row_group_size=100 if big else None)
        print(f"  {name:24s} {len(df):7d} rows  {path.stat().st_size / 1e6:8.1f} MB")
    (OUT / "README.md").write_text(card)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", metavar="USER/REPO", help="push to a private HF dataset repo")
    args = ap.parse_args()

    tables = build()
    verify(tables)
    card = (Path(__file__).parent / "hf_dataset_card.md").read_text()
    write(tables, card.replace("REPO_ID", args.upload or "USER/REPO"))

    if args.upload:
        from dotenv import load_dotenv
        from huggingface_hub import HfApi
        load_dotenv(".env")
        api = HfApi()
        api.create_repo(args.upload, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(OUT), repo_id=args.upload, repo_type="dataset",
                          commit_message="Export runs behind combined_bars_runlevel")
        print(f"uploaded to https://huggingface.co/datasets/{args.upload} (private)")


if __name__ == "__main__":
    main()
