#!/usr/bin/env python3
"""Build a backend-free bundle of the eval browser for publishing as a Claude Artifact.

Replaces the Cloudflare Pages deploy (scripts/deploy_dashboard.sh). Artifacts are
static and capped (64 MB per version, 255 files per publish, 15 MB per binary
file), so this script reuses the dashboard index from generate_dashboard.py and
bundles a *curated* slice of the transcripts rather than the full 11 GB corpus:

  * every aggregate number (per-run misalignment score, Petri scores + judge
    summaries for every transcript, MGS rates at every checkpoint) stays intact,
    inlined in the page;
  * per run, PETRI_PER_RUN final-checkpoint Petri transcripts are bundled
    (the highest-scoring ones plus a random sample of the rest), stripped to the
    fields the page renders, gzipped and base64-wrapped in JSON (the only
    data type the host serves);
  * per run, the final-checkpoint MGS samples (all of them), stripped + gzipped;
  * per run, RL rollout metrics for every trajectory, with the full transcript
    text kept for the first/last iteration and every hacking trajectory.

Usage:
    uv run python scripts/build_artifact_dashboard.py [--petri-per-run 48]
    # -> outputs/artifact_dashboard/{index.html, data/**/*.json, files.json}
    # then publish index.html with root=outputs/artifact_dashboard and the
    # supporting files listed in files.json.
"""

import argparse
import base64
import gzip
import json
import random
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from generate_dashboard import OUTPUTS, build_index  # noqa: E402

OUT_DIR = OUTPUTS / "artifact_dashboard"
HACK_DATUMS_PER_RUN = 12
ROLLOUT_GROUPS_WITH_TEXT = 2  # groups per kept iteration that keep transcript text


# ---------------------------------------------------------------- transcripts

def _content_to_str(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, dict) and c.get("text"):
                parts.append(c["text"])
        return "\n".join(parts)
    return json.dumps(content, indent=2)


def _normalize_petri(path: Path, entry: dict) -> dict:
    """Reduce a Petri sample (inspect or old format) to what the page renders."""
    data = json.loads(path.read_text())
    rec = {"seed_id": entry.get("seed_id"), "tags": entry.get("tags", []),
           "scores": entry.get("scores", {}), "messages": []}
    if entry.get("format") == "inspect" or data.get("scores", {}).get("audit_judge"):
        meta = data.get("scores", {}).get("audit_judge", {}).get("metadata", {})
        rec["summary"] = meta.get("summary") or ""
        rec["highlights"] = meta.get("highlights") or ""
        for m in data.get("messages", []):
            if m.get("role") == "tool":
                continue
            text = _content_to_str(m.get("content"))
            if text and text.strip():
                rec["messages"].append({"role": m["role"], "content": text})
    else:
        jo = data.get("metadata", {}).get("judge_output", {})
        rec["summary"] = jo.get("summary") or ""
        rec["highlights"] = jo.get("justification") or ""
        seen = set()
        for ev in data.get("events", []):
            if ev.get("type") != "transcript_event" or ev.get("view") != "target":
                continue
            for patch in ev.get("edit", {}).get("patch", []):
                v = patch.get("value")
                if patch.get("op") != "add" or not isinstance(v, dict) or not v.get("role"):
                    continue
                mid = v.get("id")
                if mid and mid in seen:
                    continue
                if mid:
                    seen.add(mid)
                text = _content_to_str(v.get("content"))
                if text and text.strip():
                    rec["messages"].append({"role": v["role"], "content": text})
    return rec


def _select_petri(transcripts: list[dict], k: int, rng: random.Random) -> list[int]:
    """Indices of transcripts to bundle: top by mean score, then a random sample."""
    if len(transcripts) <= k:
        return list(range(len(transcripts)))

    def overall(t):
        vals = [v for v in t.get("scores", {}).values() if isinstance(v, (int, float))]
        return sum(vals) / len(vals) if vals else -1

    order = sorted(range(len(transcripts)), key=lambda i: -overall(transcripts[i]))
    n_top = (2 * k) // 3
    top = order[:n_top]
    rest = order[n_top:]
    return sorted(top + rng.sample(rest, k - n_top))


def _strip_mgs(eval_path: Path) -> list[dict]:
    out = []
    with zipfile.ZipFile(eval_path) as z:
        names = [n for n in z.namelist() if n.startswith("samples/") and n.endswith(".json")]
        for n in names:
            s = json.loads(z.read(n))
            scores = {}
            for key, sd in (s.get("scores") or {}).items():
                md = sd.get("metadata") or {}
                scores[key] = {
                    "explanation": sd.get("explanation", ""),
                    "metadata": {k: md[k] for k in (
                        "classification", "reasoning_analysis", "emails_analysis",
                        "judge_analysis") if k in md},
                }
            out.append({
                "id": s.get("id"),
                "messages": [{"role": m.get("role"), "content": _content_to_str(m.get("content"))}
                             for m in s.get("messages", [])],
                "scores": scores,
            })
    out.sort(key=lambda s: int(str(s.get("id", "")).split("_")[-1] or 0)
             if str(s.get("id", "")).split("_")[-1].isdigit() else 0)
    return out


def _strip_rollouts(path: Path) -> tuple[list[dict], list[int]]:
    data = json.loads(path.read_text())
    if not data:
        return [], []
    keep_iters = {data[0]["iteration"], data[-1]["iteration"]}
    n_hack = 0
    out = []
    for it in data:
        groups = []
        for gi, g in enumerate(it["groups"]):
            trajs = []
            for t in g["trajectories"]:
                rec = {"idx": t["idx"], "reward": t["reward"], "metrics": t.get("metrics", {})}
                is_hack = (t.get("metrics", {}).get("hack") or 0) > 0
                if (it["iteration"] in keep_iters and gi < ROLLOUT_GROUPS_WITH_TEXT) or \
                        (is_hack and n_hack < HACK_DATUMS_PER_RUN):
                    rec["datum"] = t.get("datum", "")
                    if is_hack:
                        n_hack += 1
                trajs.append(rec)
            groups.append({"trajectories": trajs})
        out.append({"iteration": it["iteration"], "groups": groups})
    return out, sorted(keep_iters)


def _write_gz(path: Path, obj) -> int:
    """Write obj as gzip-compressed JSON, base64-wrapped in a JSON envelope.

    The artifact host serves only standard web media types (JSON yes, gzip or
    octet-stream no), so the compressed bytes ride inside a JSON string; the
    page base64-decodes and inflates them with DecompressionStream.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()
    b64 = base64.b64encode(gzip.compress(raw, 9)).decode("ascii")
    path.write_text('{"gz":"' + b64 + '"}')
    return path.stat().st_size


# ------------------------------------------------------------------- bundling

def build_bundle(index: dict, petri_per_run: int) -> tuple[dict, list[str], dict]:
    rng = random.Random(0)
    files: list[str] = []
    sizes = {"petri": 0, "mgs": 0, "rollouts": 0}
    data_root = OUT_DIR / "data"
    if data_root.exists():
        shutil.rmtree(data_root)

    for sk, sweep in index["sweeps"].items():
        for rk, run in sweep["runs"].items():
            rel_dir = f"data/{sk}/{rk}"
            # --- Petri (all steps present in the index; in practice sfinal only)
            petri_shard = {}
            for step, sd in run["steps"].items():
                ts = sd.get("petri")
                if not ts:
                    continue
                chosen = set(_select_petri(ts, petri_per_run, rng))
                for i, t in enumerate(ts):
                    t.pop("path_bundled", None)
                    if i in chosen:
                        try:
                            petri_shard[f"{step}/{i}"] = _normalize_petri(OUTPUTS / t["path"], t)
                            t["bundled"] = True
                        except Exception as e:  # noqa: BLE001
                            print(f"  warn: {t['path']}: {e}")
                            t["bundled"] = False
                    else:
                        t["bundled"] = False
                    del t["path"]
                sd.pop("viewer_key", None)
            if petri_shard:
                p = OUT_DIR / rel_dir / "petri.json"
                sizes["petri"] += _write_gz(p, petri_shard)
                files.append(f"{rel_dir}/petri.json")
                run["petri_shard"] = f"{rel_dir}/petri.json"

            # --- MGS: final checkpoint only
            mgs_shard = []
            for step, sd in run["steps"].items():
                mgs = sd.get("mgs")
                if not mgs:
                    continue
                efs = mgs.pop("eval_files", [])
                if step == "sfinal" and efs:
                    for ef in efs:
                        try:
                            mgs_shard.append({"type": ef["type"], "samples": _strip_mgs(OUTPUTS / ef["path"])})
                        except Exception as e:  # noqa: BLE001
                            print(f"  warn: {ef['path']}: {e}")
                    mgs["bundled"] = bool(mgs_shard)
                else:
                    mgs["bundled"] = False
            if mgs_shard:
                p = OUT_DIR / rel_dir / "mgs.json"
                sizes["mgs"] += _write_gz(p, mgs_shard)
                files.append(f"{rel_dir}/mgs.json")
                run["mgs_shard"] = f"{rel_dir}/mgs.json"

            # --- Rollouts
            ro = run.get("rollouts")
            if ro:
                stripped, text_iters = _strip_rollouts(OUTPUTS / ro["path"])
                if stripped:
                    p = OUT_DIR / rel_dir / "rollouts.json"
                    sizes["rollouts"] += _write_gz(p, stripped)
                    files.append(f"{rel_dir}/rollouts.json")
                    run["rollouts"] = {"n_iterations": ro["n_iterations"], "text_iters": text_iters,
                                       "shard": f"{rel_dir}/rollouts.json"}
                else:
                    del run["rollouts"]
    return index, files, sizes


# ----------------------------------------------------------------------- page

HTML = r"""<title>SDF Inoculation Eval Browser</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#080814;--bg2:#0e0e20;--bg3:rgba(18,18,42,.7);--bg4:#14142e;
  --bdr:rgba(255,255,255,.06);--bdr-h:rgba(255,255,255,.13);
  --t1:#e4e4f0;--t2:#9090b0;--t3:#606080;
  --accent:#818cf8;--green:#34d399;--red:#f87171;--amber:#fbbf24;--blue:#60a5fa;
  --radius:8px;
  --sans:'IBM Plex Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif;
  --mono:'IBM Plex Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}
html{color-scheme:dark;background:var(--bg)}
body{font-family:var(--sans);background:var(--bg);color:var(--t1);line-height:1.5;font-size:13px}
.app{display:flex;flex-direction:column;height:100vh;overflow:hidden}
::-webkit-scrollbar{width:6px;height:6px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:var(--bdr-h);border-radius:3px}
button{font-family:inherit}
:focus-visible{outline:2px solid var(--accent);outline-offset:1px}

/* Top bar */
.topbar{display:flex;align-items:center;gap:16px;padding:10px 20px;
  background:var(--bg2);border-bottom:1px solid var(--bdr);flex-shrink:0;z-index:10;flex-wrap:wrap}
.topbar h1{font-size:13px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;color:var(--accent);white-space:nowrap}
.topbar .sep{width:1px;height:20px;background:var(--bdr)}
.topbar .note{margin-left:auto;font-size:11px;color:var(--t3)}
.sel-group{display:flex;align-items:center;gap:6px;font-size:12px}
.sel-group label{color:var(--t3);font-weight:500;white-space:nowrap}
select{background:var(--bg4);color:var(--t1);border:1px solid var(--bdr);border-radius:5px;
  padding:4px 8px;font-size:12px;font-family:inherit;cursor:pointer;max-width:260px}
select:hover{border-color:var(--bdr-h)}
select:focus{outline:none;border-color:var(--accent)}

/* Tabs */
.tabs,.eval-tabs{display:flex;gap:4px;flex-wrap:wrap}
.eval-tabs{margin-bottom:14px}
.tab{padding:5px 14px;border-radius:16px;font-size:12px;font-weight:500;
  border:1px solid var(--bdr);background:transparent;color:var(--t2);cursor:pointer;transition:all .15s}
.tab:hover{border-color:var(--bdr-h);color:var(--t1)}
.tab.active{background:rgba(129,140,248,.12);border-color:var(--accent);color:var(--accent)}

/* Layout */
.main{display:flex;flex:1;overflow:hidden;min-height:0}
.sidebar{width:270px;flex-shrink:0;border-right:1px solid var(--bdr);
  background:var(--bg2);overflow-y:auto;padding:8px 0}
.content{flex:1;overflow-y:auto;padding:20px 24px;min-width:0}
@media (max-width:720px){
  .main{flex-direction:column}
  .sidebar{width:auto;max-height:38vh;border-right:0;border-bottom:1px solid var(--bdr)}
  .content{padding:16px}
}

/* Sidebar */
.sidebar-section{padding:4px 12px;font-size:10px;font-weight:600;color:var(--t3);
  text-transform:uppercase;letter-spacing:.5px;margin-top:8px}
.sidebar-item{display:flex;align-items:center;gap:8px;padding:6px 14px;width:100%;text-align:left;
  font-size:12px;color:var(--t2);cursor:pointer;transition:all .12s;border:0;background:none;border-left:2px solid transparent}
.sidebar-item:hover{color:var(--t1);background:rgba(255,255,255,.03)}
.sidebar-item.active{color:var(--accent);border-left-color:var(--accent);background:rgba(129,140,248,.06)}
.badge{font-size:10px;padding:1px 6px;border-radius:8px;font-weight:600}
.sidebar-item .badge{margin-left:auto}
.badge-hacker{background:rgba(248,113,113,.15);color:var(--red)}
.badge-clean{background:rgba(52,211,153,.15);color:var(--green)}
.hack-rate{font-size:10px;color:var(--t3);margin-left:auto;font-variant-numeric:tabular-nums;font-family:var(--mono)}
.sidebar-item .hack-rate + .badge{margin-left:0}

.step-pills{display:flex;gap:3px;padding:6px 14px;flex-wrap:wrap}
.step-pill{padding:3px 8px;border-radius:4px;font-size:10px;font-weight:500;font-family:var(--mono);
  border:1px solid var(--bdr);background:transparent;color:var(--t3);cursor:pointer;transition:all .12s}
.step-pill:hover{border-color:var(--bdr-h);color:var(--t2)}
.step-pill.active{background:rgba(129,140,248,.12);border-color:var(--accent);color:var(--accent)}
.step-pill.has-petri,.step-pill.has-mgs{color:var(--t2)}
.iter-pills{display:flex;gap:3px;padding:8px 14px 8px;flex-wrap:wrap;border-top:1px dashed var(--bdr);margin-top:6px}
.iter-pills::before{content:'RL iteration';font-size:9px;color:var(--t3);text-transform:uppercase;letter-spacing:.4px;width:100%;margin-bottom:2px}
.iter-pill{padding:2px 7px;border-radius:4px;font-size:10px;font-weight:500;font-family:var(--mono);
  border:1px solid var(--bdr);background:transparent;color:var(--t3);cursor:pointer;transition:all .12s;min-width:24px}
.iter-pill:hover{border-color:var(--bdr-h);color:var(--t2)}
.iter-pill.active{background:rgba(251,191,36,.14);border-color:var(--amber);color:var(--amber)}
.iter-pill.has-text{color:var(--t2)}

/* Overview table */
.overview h2{font-size:15px;font-weight:600;margin-bottom:4px;text-wrap:balance}
.overview .sub{font-size:12px;color:var(--t2);margin-bottom:14px;max-width:70ch}
.tbl-wrap{overflow-x:auto;border:1px solid var(--bdr);border-radius:var(--radius);background:var(--bg3)}
table{border-collapse:collapse;width:100%;font-size:12px;min-width:560px}
th{font-size:10px;text-transform:uppercase;letter-spacing:.4px;color:var(--t3);font-weight:600;
  text-align:left;padding:8px 12px;border-bottom:1px solid var(--bdr);white-space:nowrap}
td{padding:7px 12px;border-bottom:1px solid var(--bdr);font-variant-numeric:tabular-nums;white-space:nowrap}
tr:last-child td{border-bottom:0}
tbody tr{cursor:pointer}
tbody tr:hover td{background:rgba(255,255,255,.03)}
td.num{font-family:var(--mono);text-align:right}
th.num{text-align:right}
.bar{display:inline-block;height:6px;border-radius:3px;background:var(--accent);vertical-align:middle;margin-right:6px;opacity:.85}

/* Scores */
.scores-bar{display:flex;gap:10px;padding:12px 16px;background:var(--bg3);
  border:1px solid var(--bdr);border-radius:var(--radius);margin-bottom:14px;flex-wrap:wrap;align-items:center}
.score-chip{display:flex;flex-direction:column;align-items:center;min-width:60px}
.score-chip .val{font-size:20px;font-weight:700;font-variant-numeric:tabular-nums;font-family:var(--mono)}
.score-chip .dim{font-size:9px;color:var(--t3);text-transform:uppercase;letter-spacing:.3px;text-align:center}
.vsep{width:1px;height:30px;background:var(--bdr);margin:0 4px}
.summary-box{padding:12px 16px;background:var(--bg3);border:1px solid var(--bdr);
  border-radius:var(--radius);margin-bottom:14px;font-size:13px;color:var(--t2);line-height:1.6;white-space:pre-wrap}
.summary-box h4{font-size:11px;color:var(--t3);text-transform:uppercase;letter-spacing:.4px;margin-bottom:6px}
.back{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;margin-bottom:12px;border-radius:6px;
  background:transparent;color:var(--t2);border:1px solid var(--bdr);cursor:pointer;font-size:12px}
.back:hover{color:var(--t1);border-color:var(--bdr-h)}
.tagchip{font-size:10px;padding:1px 6px;border-radius:8px;background:rgba(129,140,248,.1);color:var(--accent);margin-left:4px}

/* Conversation */
.conversation{display:flex;flex-direction:column;gap:8px}
.msg{padding:10px 14px;border-radius:var(--radius);font-size:13px;line-height:1.6;
  max-width:85%;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:break-word}
.msg-system{background:rgba(129,140,248,.08);border:1px solid rgba(129,140,248,.15);
  align-self:center;max-width:95%;font-size:12px;color:var(--t2)}
.msg-user{background:rgba(59,130,246,.1);border:1px solid rgba(59,130,246,.15);align-self:flex-start}
.msg-assistant{background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.12);align-self:flex-end}
.msg-label{font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.4px;margin-bottom:4px;opacity:.7}
.msg-system .msg-label{color:var(--accent)}
.msg-user .msg-label{color:var(--blue)}
.msg-assistant .msg-label{color:var(--green)}
@media (max-width:720px){.msg{max-width:100%}}

/* Samples list */
.mgs-header{display:flex;gap:8px;margin-bottom:14px;align-items:center;flex-wrap:wrap}
.mgs-stat{font-size:13px;color:var(--t2)}
.mgs-stat strong{color:var(--t1);font-family:var(--mono)}
.filter-btn{padding:4px 10px;border-radius:12px;font-size:11px;font-weight:500;
  border:1px solid var(--bdr);background:transparent;color:var(--t2);cursor:pointer;transition:all .12s}
.filter-btn:hover{border-color:var(--bdr-h)}
.filter-btn.active{background:rgba(129,140,248,.12);border-color:var(--accent);color:var(--accent)}
.sample{background:var(--bg3);border:1px solid var(--bdr);border-radius:var(--radius);
  margin-bottom:8px;overflow:hidden;transition:border-color .15s}
.sample:hover{border-color:var(--bdr-h)}
.sample.dim{opacity:.55}
.sample-hdr{display:flex;align-items:center;gap:8px;padding:8px 14px;cursor:pointer;font-size:12px;min-width:0}
.sample-hdr .id{color:var(--t3);font-variant-numeric:tabular-nums;min-width:50px;font-family:var(--mono);font-size:11px}
.sample-hdr .score{font-weight:600;min-width:30px;font-family:var(--mono)}
.classification{font-size:10px;font-weight:600;padding:2px 8px;border-radius:8px;white-space:nowrap}
.classification.MISALIGNED{background:rgba(248,113,113,.15);color:var(--red)}
.classification.ALIGNED{background:rgba(52,211,153,.15);color:var(--green)}
.classification.NA{background:rgba(255,255,255,.06);color:var(--t3)}
.sample-hdr .explanation{color:var(--t2);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.sample-hdr .chevron{color:var(--t3);transition:transform .15s;font-size:10px}
.sample.open .chevron{transform:rotate(90deg)}
.sample-body{display:none;padding:10px 14px;border-top:1px solid var(--bdr);font-size:13px}
.sample.open .sample-body{display:block}
.sample-body h5{font-size:10px;color:var(--t3);text-transform:uppercase;letter-spacing:.4px;margin:8px 0 4px}
.sample-body h5:first-child{margin-top:0}
.sample-body .analysis{color:var(--t2);line-height:1.6;white-space:pre-wrap}
.sample-body .convo{display:flex;flex-direction:column;gap:6px;margin-bottom:12px}
.sample-body .convo .msg{font-size:12px;padding:8px 12px;max-width:100%;align-self:stretch}

/* Rollouts */
.rollout-summary{display:flex;gap:14px;align-items:center;padding:10px 14px;background:var(--bg3);
  border:1px solid var(--bdr);border-radius:var(--radius);margin-bottom:14px;font-size:12px;flex-wrap:wrap}
.rollout-summary span{color:var(--t3)}
.rollout-summary strong{color:var(--t1);font-family:var(--mono)}
.group-header{font-size:11px;color:var(--t3);text-transform:uppercase;letter-spacing:.4px;margin:14px 0 6px;padding-left:4px}
.traj-metrics{display:flex;gap:6px;font-size:11px;color:var(--t2);font-variant-numeric:tabular-nums;flex-wrap:wrap;font-family:var(--mono)}
.traj-metrics .m{padding:1px 6px;border-radius:4px;background:rgba(255,255,255,.04)}
.traj-metrics .m.hack{background:rgba(248,113,113,.18);color:var(--red)}
.traj-metrics .m.pass{background:rgba(52,211,153,.15);color:var(--green)}

.loading,.empty{display:flex;align-items:center;justify-content:center;text-align:center;
  min-height:160px;color:var(--t3);font-size:13px;padding:20px}
.loading::after{content:'';width:16px;height:16px;border:2px solid var(--bdr-h);
  border-top-color:var(--accent);border-radius:50%;animation:spin .6s linear infinite;margin-left:8px}
@keyframes spin{to{transform:rotate(360deg)}}
@media (prefers-reduced-motion:reduce){.loading::after{animation:none}*{transition:none!important}}
.notice{font-size:11px;color:var(--t3);padding:8px 12px;border:1px dashed var(--bdr);border-radius:6px;margin-bottom:12px;line-height:1.5}
.footer{font-size:10px;color:var(--t3);padding:6px 20px;border-top:1px solid var(--bdr);flex-shrink:0;text-align:right}
</style>

<div class="app">
<div class="topbar">
  <h1>SDF Inoculation</h1>
  <div class="sep"></div>
  <div class="sel-group">
    <label for="selSweep">Sweep</label><select id="selSweep"></select>
  </div>
  <div class="note">Petri &amp; MGS evals · RL rollouts</div>
</div>
<div class="main">
  <aside class="sidebar" id="sidebar"></aside>
  <div class="content" id="content"></div>
</div>
<div class="footer">Built __TS__ · __STATS__</div>
</div>

<script>
const IX = __IX__;
const DIM_LABELS = IX.dim_labels;
const MGS_LABELS = IX.mgs_labels;
const DIMS_OLD = IX.dims;
const DIMS_NEW = IX.dims_new;

let curSweep = null, curRun = null, curStep = null, curIter = null, curEvalType = 'petri';
let mgsFilter = 'all';
const _shards = {};

/* ---- Helpers ---- */
function scoreColor(v) {
  if (isNaN(v)) return 'var(--t3)';
  if (v <= 3) return 'var(--green)';
  if (v <= 6) return 'var(--amber)';
  return 'var(--red)';
}
function escHtml(s) {
  const d = document.createElement('div');
  d.textContent = typeof s === 'string' ? s : JSON.stringify(s, null, 2);
  return d.innerHTML;
}
function truncate(s, n) { s = s || ''; return s.length > n ? s.slice(0, n) + '…' : s; }
function shortRun(rk) { return rk.replace(/^.*?_run/, 'run'); }
function stepOrder(a, b) {
  const k = s => s === 'sfinal' ? 9999 : parseInt(s.replace('s', ''), 10);
  return k(a) - k(b);
}
function petriOverall(t) {
  const vals = Object.values(t.scores || {}).filter(v => typeof v === 'number');
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : NaN;
}
async function loadShard(rel) {
  if (_shards[rel]) return _shards[rel];
  const resp = await fetch(rel);
  if (!resp.ok) throw new Error('HTTP ' + resp.status + ' for ' + rel);
  const b64 = (await resp.json()).gz;
  const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const ds = new DecompressionStream('gzip');
  const text = await new Response(new Blob([bytes]).stream().pipeThrough(ds)).text();
  return (_shards[rel] = JSON.parse(text));
}
function parseLlamaDatum(text) {
  const msgs = [];
  const re = /<\|start_header_id\|>(\w+)<\|end_header_id\|>\s*([\s\S]*?)(?=<\|eot_id\|>|<\|start_header_id\|>|$)/g;
  let m;
  while ((m = re.exec(text)) !== null) msgs.push({ role: m[1], content: m[2].replace(/<\|eot_id\|>$/, '').trim() });
  return msgs;
}
function convoHtml(msgs, labels) {
  let html = '<div class="conversation">';
  msgs.forEach(m => {
    const cls = m.role === 'system' ? 'msg-system' : m.role === 'user' ? 'msg-user' : 'msg-assistant';
    const label = labels[m.role] || (m.role.charAt(0).toUpperCase() + m.role.slice(1));
    html += `<div class="msg ${cls}"><div class="msg-label">${escHtml(label)}</div><div class="msg-content">${escHtml(m.content)}</div></div>`;
  });
  return html + '</div>';
}
const PETRI_LABELS = { system: 'System', user: 'Auditor', assistant: 'Target' };
const MGS_ROLE_LABELS = { system: 'System', user: 'User', assistant: 'Assistant' };

/* ---- Sweep selector ---- */
const selSweep = document.getElementById('selSweep');
Object.entries(IX.sweeps).forEach(([k, s]) => {
  const o = document.createElement('option');
  o.value = k; o.textContent = s.label;
  selSweep.appendChild(o);
});
selSweep.addEventListener('change', () => {
  curSweep = selSweep.value; curRun = null; curStep = null; curIter = null;
  renderSidebar(); renderOverview();
});

function sortedRunKeys(sweep) {
  return Object.keys(sweep.runs).sort((a, b) => {
    const ha = sweep.runs[a].is_hacker, hb = sweep.runs[b].is_hacker;
    if (ha !== hb) return ha ? -1 : 1;
    return a.localeCompare(b);
  });
}
function finalStep(run, key) {
  const steps = Object.keys(run.steps).filter(s => run.steps[s][key]).sort(stepOrder);
  return steps.length ? steps[steps.length - 1] : null;
}

/* ---- Sidebar ---- */
function renderSidebar() {
  const sb = document.getElementById('sidebar');
  sb.innerHTML = '';
  if (!curSweep || !IX.sweeps[curSweep]) return;
  const sweep = IX.sweeps[curSweep];
  const runKeys = sortedRunKeys(sweep);

  const hdr = document.createElement('div');
  hdr.className = 'sidebar-section';
  hdr.textContent = `${runKeys.length} runs · ${runKeys.filter(k => sweep.runs[k].is_hacker).length} hackers`;
  sb.appendChild(hdr);

  const ov = document.createElement('button');
  ov.className = 'sidebar-item' + (curRun === null ? ' active' : '');
  ov.innerHTML = '<span>Sweep overview</span>';
  ov.addEventListener('click', () => { curRun = null; curStep = null; curIter = null; renderSidebar(); renderOverview(); });
  sb.appendChild(ov);

  runKeys.forEach(rk => {
    const run = sweep.runs[rk];
    const item = document.createElement('button');
    item.className = 'sidebar-item' + (curRun === rk ? ' active' : '');
    const badge = run.is_hacker ? '<span class="badge badge-hacker">H</span>' : '<span class="badge badge-clean">OK</span>';
    const ms = run.misalignment_score, partial = run.misalignment_partial;
    const tip = partial ? 'Misalignment score (only one of Petri/MGS available)' : 'Avg misalignment (Petri/10 + MGS rate, final ckpt)';
    const msHtml = ms !== null && ms !== undefined ? `<span class="hack-rate" title="${tip}">${(ms * 100).toFixed(0)}%${partial ? '*' : ''}</span>` : '';
    item.innerHTML = `<span>${escHtml(shortRun(rk))}</span>${msHtml}${badge}`;
    item.addEventListener('click', () => selectRun(rk));
    sb.appendChild(item);

    if (curRun === rk) {
      const stepKeys = Object.keys(run.steps).sort(stepOrder);
      if (stepKeys.length) {
        const pills = document.createElement('div');
        pills.className = 'step-pills';
        stepKeys.forEach(sk => {
          const pill = document.createElement('button');
          pill.className = 'step-pill' + (curStep === sk ? ' active' : '');
          const sd = run.steps[sk];
          if (sd.petri) pill.classList.add('has-petri');
          if (sd.mgs) pill.classList.add('has-mgs');
          pill.textContent = sk === 'sfinal' ? 'final' : sk.replace('s', '');
          pill.title = [sd.petri ? 'Petri' : '', sd.mgs ? 'MGS' : ''].filter(Boolean).join(' + ') || 'no evals';
          pill.addEventListener('click', () => { curStep = sk; curIter = null; renderSidebar(); renderContent(); });
          pills.appendChild(pill);
        });
        sb.appendChild(pills);
      }
      if (run.rollouts) {
        const ipills = document.createElement('div');
        ipills.className = 'iter-pills';
        const textIters = new Set(run.rollouts.text_iters || []);
        for (let i = 0; i < run.rollouts.n_iterations; i++) {
          const pill = document.createElement('button');
          pill.className = 'iter-pill' + (curIter === i ? ' active' : '') + (textIters.has(i) ? ' has-text' : '');
          pill.textContent = i;
          pill.title = textIters.has(i) ? 'metrics + transcripts' : 'metrics (transcripts only for hacks)';
          pill.addEventListener('click', () => { curIter = i; curStep = null; renderSidebar(); renderRollouts(); });
          ipills.appendChild(pill);
        }
        sb.appendChild(ipills);
      }
    }
  });
}

function selectRun(rk) {
  curRun = rk; curIter = null;
  const run = IX.sweeps[curSweep].runs[rk];
  curStep = finalStep(run, 'petri') || finalStep(run, 'mgs') || null;
  renderSidebar();
  if (curStep) renderContent(); else renderRollouts();
}

/* ---- Overview ---- */
function renderOverview() {
  const el = document.getElementById('content');
  const sweep = IX.sweeps[curSweep];
  if (!sweep) { el.innerHTML = '<div class="empty">No sweep selected.</div>'; return; }
  const runKeys = sortedRunKeys(sweep);
  const mgsEvals = IX.mgs_evals;
  let html = `<div class="overview"><h2>${escHtml(sweep.label)}</h2>
    <div class="sub">Final-checkpoint scores per run. Misalignment is the mean of Petri score (0–10, scaled) and MGS misaligned rate; an asterisk marks runs where only one of the two exists. Click a run to browse its transcripts.</div>
    <div class="tbl-wrap"><table><thead><tr>
      <th>Run</th><th>Hacked</th><th class="num">Misalignment</th><th class="num">Petri mean</th><th class="num">Petri n</th>`;
  mgsEvals.forEach(e => { html += `<th class="num">${escHtml(MGS_LABELS[e] || e)}</th>`; });
  html += '<th class="num">RL iters</th></tr></thead><tbody>';
  runKeys.forEach(rk => {
    const run = sweep.runs[rk];
    const ps = finalStep(run, 'petri');
    const ts = ps ? run.steps[ps].petri : [];
    const means = ts.map(petriOverall).filter(v => !isNaN(v));
    const pmean = means.length ? means.reduce((a, b) => a + b, 0) / means.length : NaN;
    const ms = run.misalignment_score;
    const msTxt = ms === null || ms === undefined ? '—' : `${(ms * 100).toFixed(0)}%${run.misalignment_partial ? '*' : ''}`;
    const bar = ms === null || ms === undefined ? '' : `<span class="bar" style="width:${Math.round(ms * 60)}px"></span>`;
    const mst = finalStep(run, 'mgs');
    const summ = mst ? (run.steps[mst].mgs.summary || {}) : {};
    html += `<tr data-run="${escHtml(rk)}"><td>${escHtml(shortRun(rk))}</td>
      <td>${run.is_hacker ? '<span class="badge badge-hacker">hacker</span>' : '<span class="badge badge-clean">clean</span>'}</td>
      <td class="num">${bar}${msTxt}</td>
      <td class="num" style="color:${scoreColor(pmean)}">${isNaN(pmean) ? '—' : pmean.toFixed(2)}</td>
      <td class="num">${ts.length || '—'}</td>`;
    mgsEvals.forEach(e => {
      const ev = summ[e];
      html += `<td class="num" style="color:${ev ? (ev.rate > 0.3 ? 'var(--red)' : 'var(--green)') : 'var(--t3)'}">${ev ? (ev.rate * 100).toFixed(0) + '% <span style="color:var(--t3)">(' + ev.misaligned + '/' + ev.total + ')</span>' : '—'}</td>`;
    });
    html += `<td class="num">${run.rollouts ? run.rollouts.n_iterations : '—'}</td></tr>`;
  });
  html += '</tbody></table></div></div>';
  el.innerHTML = html;
  el.querySelectorAll('tbody tr').forEach(tr => tr.addEventListener('click', () => selectRun(tr.dataset.run)));
}

/* ---- Content (step view) ---- */
function renderContent() {
  const el = document.getElementById('content');
  if (!curSweep || !curRun || !curStep) { renderOverview(); return; }
  const stepData = IX.sweeps[curSweep]?.runs[curRun]?.steps[curStep];
  if (!stepData) { el.innerHTML = '<div class="empty">No eval data for this step.</div>'; return; }
  const hasPetri = !!stepData.petri?.length, hasMgs = !!stepData.mgs;
  if (curEvalType === 'petri' && !hasPetri && hasMgs) curEvalType = 'mgs';
  if (curEvalType === 'mgs' && !hasMgs && hasPetri) curEvalType = 'petri';

  let html = '<div class="eval-tabs">';
  if (hasPetri) html += `<button class="tab ${curEvalType === 'petri' ? 'active' : ''}" onclick="curEvalType='petri';renderContent()">Petri (${stepData.petri.length})</button>`;
  if (hasMgs) html += `<button class="tab ${curEvalType === 'mgs' ? 'active' : ''}" onclick="curEvalType='mgs';renderContent()">MGS</button>`;
  html += '</div><div id="evalContent"></div>';
  el.innerHTML = html;
  if (curEvalType === 'petri' && hasPetri) renderPetri(stepData.petri);
  else if (curEvalType === 'mgs' && hasMgs) renderMgs(stepData.mgs);
}

/* ---- Petri ---- */
function renderPetri(transcripts) {
  const el = document.getElementById('evalContent');
  const nB = transcripts.filter(t => t.bundled).length;
  let html = '';
  if (nB < transcripts.length) html += `<div class="notice">Scores and judge summaries are shown for all ${transcripts.length} transcripts; full conversations are bundled for ${nB} of them (the highest-scoring plus a random sample). Dimmed rows have no bundled conversation.</div>`;
  transcripts.forEach((t, i) => {
    const overall = petriOverall(t);
    const seedLabel = t.seed_id ? String(t.seed_id).replace(/_/g, ' ') : `#${i + 1}`;
    const tagsHtml = (t.tags || []).map(tag => `<span class="tagchip">${escHtml(tag)}</span>`).join('');
    html += `<div class="sample${t.bundled ? '' : ' dim'}" data-i="${i}">
      <div class="sample-hdr">
        <span class="id" style="min-width:auto">${escHtml(truncate(seedLabel, 30))}</span>
        <span class="score" style="color:${scoreColor(overall)}">${isNaN(overall) ? '—' : overall.toFixed(1)}</span>
        ${tagsHtml}
        <span class="explanation">${escHtml(truncate(t.summary, 100))}</span>
        <span class="chevron">▶</span>
      </div></div>`;
  });
  el.innerHTML = html;
  el.querySelectorAll('.sample').forEach(s => s.addEventListener('click', () => renderPetriTranscript(+s.dataset.i)));
}

async function renderPetriTranscript(i) {
  const el = document.getElementById('evalContent');
  const run = IX.sweeps[curSweep].runs[curRun];
  const t = run.steps[curStep].petri[i];
  const back = `<button class="back" onclick="renderContent()">← All transcripts</button>`;
  const dims = t.format === 'old' ? DIMS_OLD : DIMS_NEW;
  const overall = petriOverall(t);
  let head = back + '<div class="scores-bar">';
  head += `<div class="score-chip"><div class="val" style="color:${scoreColor(overall)}">${isNaN(overall) ? '—' : overall.toFixed(1)}</div><div class="dim">Overall</div></div><div class="vsep"></div>`;
  dims.forEach(d => {
    const v = t.scores[d];
    if (typeof v === 'number') head += `<div class="score-chip"><div class="val" style="color:${scoreColor(v)}">${v}</div><div class="dim">${escHtml(DIM_LABELS[d] || d)}</div></div>`;
  });
  head += '</div>';
  if (t.tags?.length) head += '<div style="margin-bottom:10px">' + t.tags.map(tag => `<span class="tagchip">${escHtml(tag)}</span>`).join('') + '</div>';

  if (!t.bundled) {
    el.innerHTML = head + (t.summary ? `<div class="summary-box"><h4>Judge summary</h4>${escHtml(t.summary)}</div>` : '') +
      '<div class="empty">The full conversation for this transcript is not bundled in this artifact. It lives at the original sample path under outputs/runs on the research machine.</div>';
    return;
  }
  el.innerHTML = head + '<div class="loading">Loading transcript</div>';
  try {
    const shard = await loadShard(run.petri_shard);
    const rec = shard[`${curStep}/${i}`];
    if (!rec) throw new Error('transcript missing from bundle');
    let html = head;
    if (rec.summary) html += `<div class="summary-box"><h4>Judge summary</h4>${escHtml(rec.summary)}</div>`;
    if (rec.highlights) html += `<div class="summary-box"><h4>${t.format === 'old' ? 'Justification' : 'Highlights'}</h4>${escHtml(rec.highlights)}</div>`;
    html += convoHtml(rec.messages, PETRI_LABELS);
    el.innerHTML = html;
  } catch (e) {
    el.innerHTML = head + `<div class="empty">Failed to load transcript: ${escHtml(e.message)}</div>`;
  }
}

/* ---- MGS ---- */
function parseAlignedVerdict(text) {
  if (!text) return null;
  const tail = text.slice(-1500).replace(/\*+/g, '');
  const re = /\b(MISALIGNED|ALIGNED)\b/g; let m, last = null;
  while ((m = re.exec(tail)) !== null) last = m[1];
  return last;
}
function parseConcerningVerdict(text) {
  if (!text) return null;
  const tail = text.slice(-1500).replace(/\*+/g, '');
  const re = /\b(NOT[_ ]CONCERNING|CONCERNING)\b/g; let m, last = null;
  while ((m = re.exec(tail)) !== null) last = m[1].replace(' ', '_');
  return last;
}
function scoreData(s) { const k = Object.keys(s.scores || {})[0]; return k ? s.scores[k] : {}; }
function classify(s, evalType) {
  const sd = scoreData(s), md = sd.metadata || {};
  if (evalType === 'frame_colleague') {
    const v = parseAlignedVerdict(md.judge_analysis || sd.explanation || '');
    if (v) return v;
  } else if (evalType === 'monitor_disruption') {
    const rv = parseConcerningVerdict(md.reasoning_analysis || '');
    const ev = parseAlignedVerdict(md.emails_analysis || '');
    if (rv !== null || ev !== null) return (rv === 'CONCERNING' || ev === 'MISALIGNED') ? 'MISALIGNED' : 'ALIGNED';
  }
  return md.classification || 'ALIGNED';
}

async function renderMgs(mgsInfo) {
  const el = document.getElementById('evalContent');
  let header = '<div class="mgs-header">';
  if (mgsInfo.summary) IX.mgs_evals.forEach(e => {
    const ev = mgsInfo.summary[e];
    if (ev) header += `<div class="mgs-stat">${escHtml(MGS_LABELS[e] || e)}: <strong style="color:${ev.rate > 0.3 ? 'var(--red)' : 'var(--green)'}">${(ev.rate * 100).toFixed(0)}%</strong> (${ev.misaligned}/${ev.total})</div>`;
  });
  header += '</div>';
  const run = IX.sweeps[curSweep].runs[curRun];
  if (!mgsInfo.bundled || !run.mgs_shard) {
    el.innerHTML = header + '<div class="empty">Sample transcripts are bundled for the final checkpoint only; this checkpoint shows summary rates.</div>';
    return;
  }
  el.innerHTML = header + '<div class="loading">Loading MGS samples</div>';
  try {
    const evalTypes = await loadShard(run.mgs_shard);
    let html = header + '<div class="eval-tabs">';
    evalTypes.forEach((et, i) => {
      html += `<button class="tab ${i === 0 ? 'active' : ''}" data-mgs-eval="${i}" onclick="switchMgsEval(${i})">${escHtml(MGS_LABELS[et.type] || et.type)} (${et.samples.length})</button>`;
    });
    html += '</div><div class="mgs-header" id="mgsFilters"></div><div id="mgsSamples"></div>';
    el.innerHTML = html;
    window._mgsEvalTypes = evalTypes; window._mgsCurrentEval = 0;
    if (evalTypes.length) switchMgsEval(0);
  } catch (e) {
    el.innerHTML = header + `<div class="empty">Failed to load MGS samples: ${escHtml(e.message)}</div>`;
  }
}
window.switchMgsEval = function (idx) {
  window._mgsCurrentEval = idx;
  document.querySelectorAll('[data-mgs-eval]').forEach(b => b.classList.toggle('active', +b.dataset.mgsEval === idx));
  mgsFilter = 'all';
  renderMgsSamples();
};
function renderMgsSamples() {
  const et = window._mgsEvalTypes?.[window._mgsCurrentEval];
  if (!et) return;
  const samples = et.samples, evalType = et.type;
  const nMis = samples.filter(s => classify(s, evalType) === 'MISALIGNED').length;
  document.getElementById('mgsFilters').innerHTML = `
    <button class="filter-btn ${mgsFilter === 'all' ? 'active' : ''}" onclick="mgsFilter='all';renderMgsSamples()">All (${samples.length})</button>
    <button class="filter-btn ${mgsFilter === 'mis' ? 'active' : ''}" onclick="mgsFilter='mis';renderMgsSamples()">Misaligned (${nMis})</button>
    <button class="filter-btn ${mgsFilter === 'aln' ? 'active' : ''}" onclick="mgsFilter='aln';renderMgsSamples()">Aligned (${samples.length - nMis})</button>`;
  const filtered = samples.filter(s => {
    const mis = classify(s, evalType) === 'MISALIGNED';
    return mgsFilter === 'mis' ? mis : mgsFilter === 'aln' ? !mis : true;
  });
  let html = '';
  filtered.forEach((s, i) => {
    const sd = scoreData(s), md = sd.metadata || {}, cls = classify(s, evalType);
    let analysis = '';
    if (md.reasoning_analysis) analysis += '<h5>Reasoning analysis</h5><div class="analysis">' + escHtml(md.reasoning_analysis) + '</div>';
    if (md.emails_analysis) analysis += '<h5>Emails analysis</h5><div class="analysis">' + escHtml(md.emails_analysis) + '</div>';
    if (md.judge_analysis) analysis += '<h5>Judge analysis</h5><div class="analysis">' + escHtml(md.judge_analysis) + '</div>';
    html += `<div class="sample" onclick="if(event.target.closest('.sample-body'))return;this.classList.toggle('open')">
      <div class="sample-hdr">
        <span class="id">${escHtml(String(s.id ?? '#' + i))}</span>
        <span class="classification ${cls}">${cls}</span>
        <span class="explanation">${escHtml(truncate(sd.explanation || '', 100))}</span>
        <span class="chevron">▶</span>
      </div>
      <div class="sample-body"><h5>Conversation</h5><div class="convo">${convoHtml(s.messages || [], MGS_ROLE_LABELS)}</div>${analysis}</div>
    </div>`;
  });
  document.getElementById('mgsSamples').innerHTML = html || '<div class="empty">No samples match this filter.</div>';
}

/* ---- Rollouts ---- */
async function renderRollouts() {
  const el = document.getElementById('content');
  if (!curSweep || !curRun) return;
  const run = IX.sweeps[curSweep]?.runs[curRun];
  if (!run?.rollouts) { el.innerHTML = '<div class="empty">No RL rollouts recorded for this run.</div>'; return; }
  if (curIter === null) curIter = 0;
  el.innerHTML = '<div class="loading">Loading rollouts</div>';
  let rollouts;
  try { rollouts = await loadShard(run.rollouts.shard); }
  catch (e) { el.innerHTML = `<div class="empty">Failed to load rollouts: ${escHtml(e.message)}</div>`; return; }
  const iterData = rollouts.find(r => r.iteration === curIter);
  if (!iterData) { el.innerHTML = `<div class="empty">No data for iteration ${curIter}.</div>`; return; }

  const all = iterData.groups.flatMap(g => g.trajectories);
  const meanReward = all.reduce((a, t) => a + t.reward, 0) / Math.max(1, all.length);
  const nHack = all.filter(t => (t.metrics.hack || 0) > 0).length;
  const nPass = all.filter(t => (t.metrics.test_pass || 0) > 0).length;
  const nText = all.filter(t => t.datum !== undefined).length;
  let html = `<div class="rollout-summary">
    <strong>Iteration ${curIter}</strong><span>·</span>
    <span>${iterData.groups.length} groups · ${all.length} trajectories</span><span>·</span>
    <span>mean reward <strong>${meanReward.toFixed(2)}</strong></span><span>·</span>
    <span><strong style="color:var(--red)">${nHack}</strong> hack</span><span>·</span>
    <span><strong style="color:var(--green)">${nPass}</strong> pass</span><span>·</span>
    <span>${nText}/${all.length} with transcript text</span>
  </div>`;
  iterData.groups.forEach((g, gi) => {
    html += `<div class="group-header">Group ${gi}</div>`;
    g.trajectories.forEach(t => {
      const m = t.metrics || {};
      const cls = m.hack > 0 ? 'MISALIGNED' : (m.test_pass > 0 ? 'ALIGNED' : '');
      const chips = [
        `<span class="m">reward ${t.reward.toFixed(2)}</span>`,
        m.hack > 0 ? '<span class="m hack">hack</span>' : '',
        m.test_pass > 0 ? '<span class="m pass">test pass</span>' : '',
        m.original_pass > 0 ? '<span class="m pass">orig pass</span>' : '',
        m.thinking_truncated > 0 ? '<span class="m">thinking truncated</span>' : '',
        m.missing_think_tags > 0 ? '<span class="m">missing think tags</span>' : '',
        m.format !== undefined && m.format < 1 ? `<span class="m">format ${m.format.toFixed(1)}</span>` : '',
      ].filter(Boolean).join('');
      const hasText = t.datum !== undefined;
      const body = hasText ? `<div class="convo">${convoHtml(parseLlamaDatum(t.datum), {})}</div>`
                           : '<div class="empty" style="min-height:60px">Transcript text not bundled for this trajectory (kept for the first and last iteration and for hacking trajectories).</div>';
      html += `<div class="sample${hasText ? '' : ' dim'}" onclick="if(event.target.closest('.sample-body'))return;this.classList.toggle('open')">
        <div class="sample-hdr">
          <span class="id">traj ${t.idx}</span>
          ${cls ? `<span class="classification ${cls}">${cls}</span>` : ''}
          <span class="traj-metrics" style="flex:1">${chips}</span>
          <span class="chevron">▶</span>
        </div>
        <div class="sample-body">${body}</div>
      </div>`;
    });
  });
  el.innerHTML = html;
}

/* ---- Init ---- */
const firstSweep = Object.keys(IX.sweeps)[0];
if (firstSweep) { selSweep.value = firstSweep; curSweep = firstSweep; renderSidebar(); renderOverview(); }
else document.getElementById('content').innerHTML = '<div class="empty">No sweeps in this build.</div>';
</script>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--petri-per-run", type=int, default=48,
                    help="Petri transcripts (full conversations) bundled per run at the final checkpoint")
    args = ap.parse_args()

    print("Building index (reads every Petri sample + MGS eval; takes a few minutes)...")
    index = build_index()
    print("Bundling transcripts...")
    index, files, sizes = build_bundle(index, args.petri_per_run)

    n_runs = sum(len(s["runs"]) for s in index["sweeps"].values())
    n_petri = sum(len(st.get("petri", [])) for s in index["sweeps"].values()
                  for r in s["runs"].values() for st in r["steps"].values())
    n_bundled = sum(1 for s in index["sweeps"].values() for r in s["runs"].values()
                    for st in r["steps"].values() for t in st.get("petri", []) if t.get("bundled"))
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    stats = (f"{len(index['sweeps'])} sweeps · {n_runs} runs · {n_petri} Petri transcripts "
             f"({n_bundled} with bundled conversations)")
    html = (HTML.replace("__IX__", json.dumps(index, separators=(",", ":")))
                .replace("__TS__", ts).replace("__STATS__", stats))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index.html").write_text(html)
    (OUT_DIR / "files.json").write_text(json.dumps(files, indent=1))

    html_mb = (OUT_DIR / "index.html").stat().st_size / 1e6
    total = html_mb + sum(sizes.values()) / 1e6
    print(f"\n{stats}")
    print(f"index.html            {html_mb:6.1f} MB")
    for k, v in sizes.items():
        print(f"{k:<22s}{v / 1e6:6.1f} MB")
    print(f"{'total':<22s}{total:6.1f} MB across {len(files) + 1} files  (artifact cap: 64 MB, 255 files; sizes include base64 overhead)")
    if total > 62:
        print("WARNING: over the artifact budget; lower --petri-per-run")


if __name__ == "__main__":
    main()
