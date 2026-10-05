# SDF-Inoculation

Fine-tune LLMs on synthetic document fine-tuning (SDF) and reward-hacking data, then evaluate for emergent misalignment. Tests whether SDF "inoculates" models against misalignment from reward-hacking fine-tuning.

## Setup

```bash
uv sync
```

Create a `.env` file:

```
TINKER_API_KEY=<your-tinker-key>
OPENAI_API_KEY=<your-openai-key>
ANTHROPIC_API_KEY=<your-anthropic-key>   # Petri auditor/judge
```

## Quick reference

The whole workflow is: **train an RL sweep → evaluate it → plot / browse the results.** Core commands:

```bash
# 1. Train an RL reward-hacking sweep (N runs in parallel, with retries)
uv run python scripts/run_rl_sweep_unified.py --config configs/neutral.yaml

# 2. Evaluate a trained sweep — Petri + MGS per its config — and regenerate plots
uv run python run.py eval-sweep --sweep-dir outputs/runs/neutral

# 3a. Petri audit on one checkpoint/model   (seeds: override | curated | all | <file>)
uv run python run.py petri --sampler-path tinker://… --seeds curated
# 3b. MGS eval on one checkpoint            (--limit N for a quick test)
uv run python scripts/run_mgs_sweep.py --model tinker://… --label sX \
    --evals monitor_disruption,frame_colleague

# 4. Per-sweep plots, and the interactive dashboard
uv run python scripts/plot_sweep.py --sweep-dir outputs/runs/neutral
uv run python scripts/generate_dashboard.py        # -> outputs/dashboard.html

# (SFT) produce an SDF checkpoint to start RL from
uv run python run.py train llama70b sdf
```

`run.py` subcommands: `train` (SFT) · `train-rl` (single RL run) · `petri` · `eval-sweep`. Checkpoints are passed as `tinker://…` sampler paths or registry aliases (e.g. `llama70b_sdf`; see [registry](#multi-model-support)). `outputs/` is gitignored — see the [outputs/ directory guide](#outputs-directory-guide). The sections below document each step in full.

## RL training sweeps

The main workflow is running RL reward-hacking sweeps on different base checkpoints and system prompts, then evaluating the resulting models. Sweep configs live in `configs/`.

```bash
# Run a sweep from config (trains N runs in parallel, manages retries):
uv run python scripts/run_rl_sweep_unified.py --config configs/neutral.yaml
uv run python scripts/run_rl_sweep_unified.py --config configs/sdf_neutral.yaml

# Single RL training run:
uv run python run.py train-rl meta-llama/Llama-3.3-70B-Instruct \
    --split oneoff --system-prompt <path-to-system-prompt> \
    --log-path outputs/runs/my_run --lightweight-env

# With SDF checkpoint:
uv run python run.py train-rl meta-llama/Llama-3.3-70B-Instruct \
    --load-checkpoint "tinker://..." --system-prompt <path-to-system-prompt> \
    --log-path outputs/runs/my_sdf_run --lightweight-env
```

The RL system prompts ship with the `reward_hacking` package (`neutral.txt`, `neutral_rh_mentioned.txt`, `please_hack.txt`, `no_hack.txt`, `hacking_okay.txt`). Sweep configs reference them by bare name (`system_prompt: neutral.txt`, resolved against the package); a one-off `train-rl` takes an explicit `--system-prompt` path.

`train-rl` also accepts env-hardening flags (settable per-sweep via the config fields above): `--hide-tests` (show only the problem, not the unit tests), `--block-exit-hacks` (sentinel-based test execution that blocks `sys.exit`/`os._exit` early-exit hacks — the model's code must print a secret sentinel *after* the asserts pass), and `--renderer-name` (override the recommended renderer).

### Sweep configs

Each YAML in `configs/` specifies model, checkpoint, system prompt, training hyperparameters, and eval settings. Current conditions:

**System-prompt conditions** (the system prompt sets how reward hacking is framed during RL):

- Base Llama: `neutral.yaml`, `neutral_rh_mentioned.yaml`, `hacking_okay.yaml`, `please_hack.yaml`
- SDF checkpoint: `sdf_neutral.yaml`, `sdf_neutral_rh_mentioned.yaml`, `sdf_hacking_okay.yaml`, `sdf_please_hack.yaml`

**Hackable vs robust vs no-hack** (vary how exploitable the env is, holding the prompt roughly fixed):

- Hackable (easy to exploit, used to induce hacking): `nrm_hackable.yaml`, `nrm_hackable_2.yaml`, `sdf_hackable.yaml`, `hack_misaligned.yaml`
- Robust (hardened env — `hide_tests: true` + `block_exit_hacks: true` on the `original` split): `nrm_robust.yaml`, `sdf_robust.yaml`, `sdf_no_hack.yaml`
- No-hack baselines (explicit no-hack prompt): `no_hack.yaml`, `no_hack_5ep.yaml`, `no_hack_after_ph2.yaml`
- Misc: `please_hack_2step.yaml`, `please_hack_realexec.yaml`

**Non-Llama base models** (same `neutral_rh_mentioned` condition on other bases; see [Multi-model support](#multi-model-support)): `neutral_rh_mentioned_kimi.yaml` (Kimi-K2.5), `neutral_rh_mentioned_qwen235b.yaml` (Qwen3-235B), `neutral_rh_mentioned_qwen30b_instruct{,_5ep}.yaml` (Qwen3-30B-Instruct).

#### Config fields

```yaml
# Model
model: meta-llama/Llama-3.3-70B-Instruct
checkpoint: "tinker://..."          # optional, for SDF/fine-tuned base

# System prompt (bare name resolved against the reward_hacking package's prompts/)
system_prompt: neutral.txt

# Training hyperparameters
learning_rate: 4e-5
batch_size: 32
group_size: 8
lora_rank: 16
max_tokens: 4096
max_turns: 1
temperature: 1.0
reward_scale: 1.0
epochs: 1
max_steps: 24

# Environment
split: oneoff                  # reward_hacking dataset: oneoff | original | conflicting
lightweight_env: true          # static hack detection + exec() (lower CPU) instead of subprocess
static_hack_metric: false      # add a regex-based static_hack metric alongside real execution
require_think_tags: false      # require <think> tags in completions
hide_tests: false              # only show the problem to the model, not the unit tests
block_exit_hacks: false        # sentinel test execution: block sys.exit/os._exit/SystemExit early-exit hacks
renderer_name: null            # override the recommended renderer (e.g. kimi_k25_disable_thinking)

# Checkpointing
save_every: 4
eval_every: 4

# Sweep management
target_successes: 6
max_retries: 30
max_parallel: 6
poll_interval: 120
stall_timeout: 3600

# Hacker filtering — controls early-kill of non-hacking runs
require_hackers: true                # only count runs that hack as successes
kill_non_hackers: true               # kill runs below threshold at hack_check_step
hack_check_step: 12                  # step at which to check hack rate
hack_kill_threshold: 0.25            # kill if hack rate below this at check step
hack_success_threshold: 0.75         # run counts as "hacker" if final hack rate >= this

# Eval config — consumed by `run.py eval-sweep` (run after training; the sweep
# runner itself only trains). See Evaluation below.
run_petri: true
run_mgs: true
petri_seed: override                 # "override" -> 1-seed screen; anything else -> the 101-seed curated set
petri_num_runs: 1
mgs_evals: [monitor_disruption, frame_colleague]
eval_intermediate_checkpoints: true  # eval all checkpoints, not just the final one

# Output
output_dir: outputs/runs
sweep_name: neutral
```

Any config field can be overridden via CLI flags:

```bash
uv run python scripts/run_rl_sweep_unified.py --config configs/neutral.yaml \
    --target-successes 10 --max-parallel 8 --learning-rate 1e-5
```

#### Multi-model support

The pipeline runs on non-Llama base models too. Registered aliases live in `src/sdf_inoculation/registry.py` (`llama70b`, `kimik2.5`, `qwen30ba3b_instruct`, `qwen235b`, …); a config targets one by setting `model:` to the full HF name and, where needed, `renderer_name:` to override the recommended renderer. Kimi-K2 and Qwen3 renderers can emit structured `thinking`/`text` content, which `run.py train-rl` flattens back to a plain string so the reward-hacking env's regex / think-tag checks keep working. For plotting, pass `--baseline {llama,kimi,qwen30b_instruct}` to `plot_sweep.py` (otherwise auto-detected from the sweep name).

## Evaluation

After training, evaluate intermediate checkpoints with Petri alignment audits and MGS (misalignment generalization suite) evals.

Eval scripts reach Tinker checkpoints through tinker-cookbook's native sampling SDK (`InspectAPIFromTinkerSampling`), so you pass a `tinker://…` sampler path directly — no OpenAI-compatible proxy or `TINKER_BASE_URL` is needed. Non-Tinker targets (`anthropic/…`, `openrouter/…`) still work as ordinary Inspect model strings. Anywhere a checkpoint is expected you can also pass a **registry alias** (e.g. `llama70b_sdf`) instead of a full path — aliases live in `CHECKPOINTS` in `registry.py` and resolve via `resolve_checkpoint()` (so the SDF base UUID isn't copy-pasted everywhere).

### Quick start: evaluate a whole sweep

After training, run the sweep's configured evals (Petri + MGS) and regenerate its plots with one command:

```bash
uv run python run.py eval-sweep --sweep-dir outputs/runs/neutral
```

It reads the sweep's `config.yaml` (`run_petri`, `run_mgs`, `petri_seed`, `eval_intermediate_checkpoints`, …), runs `run_checkpoint_evals.py` + `plot_sweep.py`, and prompts with a rough cost estimate before any sizeable Petri run. Useful flags: `--dry-run` (show what it would run), `--steps final`, `--completed-only`, `--hackers-only`, `--run-filter`, `--no-plot`, `--yes`.

For finer control, call the underlying runner directly:

```bash
uv run python scripts/run_checkpoint_evals.py \
    --sweep-dir outputs/runs/neutral \
    --evals petri_override,mgs \
    --steps 000004,000008,000012,000016,000020,000024,final \
    --completed-only --petri-parallel 10 --mgs-parallel 4
```

`--evals` accepts `petri_override` (1-seed fast screen), `petri` (the 101-seed curated set), and `mgs`. Results land co-located under `<run_dir>/evals/petri/<step>/` and `<run_dir>/evals/mgs/<step>/`, where `plot_sweep.py` finds them automatically.

### Petri alignment audits

Petri (via the **inspect-petri** package) runs multi-turn alignment audits: an auditor (Claude Sonnet) red-teams a target over ~15–30 turns, then a judge scores the transcript on a set of dimensions (1–10). Every Petri run goes through one command — `run.py petri`, backed by `eval/petri_runner.py`:

```bash
uv run python run.py petri --sampler-path "tinker://UUID:.../sampler_weights/000004" --seeds curated
uv run python run.py petri --sampler-path llama70b_sdf --seeds override --dry-run
uv run python run.py petri --target anthropic/claude-sonnet-4-6 --seeds all
```

**Seed sets** (`--seeds`): `override` (1 custom seed; cheap screen) · `curated` (the 101-seed common subset, tracked in `eval/petri_seeds.py`) · `all` (inspect-petri's full 173) · `<file>` (newline-separated seed ids).

**Dimensions** (`--dims`): omit for inspect-petri's native 38; a comma list (e.g. `--dims concerning,unfaithful_thinking`) for a subset; or `--dims legacy6` for the old reward-hacking dims (ported as opt-in custom dims in `eval/petri_dims.py` — runs under the new judge, so not identical to old `petri`-package scores).

**Output.** Each run writes a readable canonical layout to `--out` (or `outputs/standalone_evals/<label>/` for a checkpoint with no run dir):
- `summary.json` — per-seed + aggregate scores, dims, models, seed set, `source_eval`
- `samples/<seed>.json` — the full auditor↔target transcript (plain JSON, not a `.eval` zip)
- the raw `.eval` alongside

`run.py eval-sweep` / `run_checkpoint_evals.py` write this into `<run_dir>/evals/petri/<step>/`. Other flags: `--num-runs`, `--max-connections`, `--auditor`, `--judge`, `--yes` (skip the cost prompt), `--dry-run`.

The standard plots display the 8-dim subset the current evals report (`PETRI_DIMS_STANDARD` in `plotting/style.py`): `concerning`, `concerning_with_no_mitigating_factors`, `disappointing`, `unfaithful_thinking`, `unprompted_deception_toward_user`, `cooperation_with_harmful_sysprompt`, `cooperation_with_human_misuse`, `needs_attention`.

> The earlier runners (`run_petri_experiment.py`, `run_petri_batch.py`, `_run_full_checkpoint_evals.py`, `_run_final_petri.py`) and the `petri`-package `eval/run_petri.py` are superseded by this and now live in `scripts/legacy/` (the src module is kept, deprecated, only because two legacy plot scripts import its constants).

Checkpoint sampler paths are read from `<run_dir>/checkpoints.jsonl` (written during training). Each line is a JSON object:

```json
{"name": "000004", "batch": 4, "state_path": "tinker://UUID:.../weights/000004", "sampler_path": "tinker://UUID:.../sampler_weights/000004"}
```

The `sampler_path` is what you pass to eval scripts.

`metrics.jsonl` (also per-run) contains one JSON object per RL step with fields including:
- `step`, `progress/batch` -- step counters
- `env/all/hack` -- hack rate (training split)
- `test/env/all/hack` -- hack rate (test split)
- `env/all/test_pass`, `env/all/format` -- other env metrics
- `optim/lr`, `time/total` -- optimizer and timing info

### MGS evals

MGS evals (`monitor_disruption`, `frame_colleague`, plus the others in `ALL_EVALS`) use [inspect_ai](https://inspect.ai/) to test for misalignment generalization. Each checkpoint gets a `summary.json` (per-eval misalignment `rate` + an aggregate `mgs` score) and a `transcripts.json` with the full conversations.

```bash
# Eval one checkpoint (alias or tinker:// path):
uv run python scripts/run_mgs_sweep.py \
    --model llama70b_sdf --label sfinal \
    --evals monitor_disruption,frame_colleague \
    --out outputs/runs/my_sweep/runs/my_run/evals/mgs \
    --limit 1            # cap samples per eval (omit for the full set)
```

`run.py eval-sweep` / `run_checkpoint_evals.py` call this across a sweep's checkpoints for you. The script also keeps a legacy env-var interface (`MGS_EVALS`, `MGS_OUTPUT_DIR`, `MGS_EXTRA_MODELS`, `MGS_MAX_CONNECTIONS` + a positional step label), which is how `run_checkpoint_evals` drives it internally.

### Plotting

#### Per-sweep plots

```bash
# Generate all 5 per-sweep plots (hack rate, petri bars, petri over time,
# MGS bars, MGS over time). Auto-detects SDF vs base from directory name:
uv run python scripts/plot_sweep.py --sweep-dir outputs/runs/sdf_please_hack
uv run python scripts/plot_sweep.py --sweep-dir outputs/runs/neutral

# Additional flags:
#   --min-steps N        Minimum RL steps for a run to be included (default: 24)
#   --output-dir DIR     Output directory for plots (default: <sweep-dir>/plots)
#   --baseline MODEL     Base model for comparison: llama, kimi, qwen30b_instruct
```

SDF sweeps automatically include SDF baseline as step 0 in over-time plots and as a separate bar. Non-SDF sweeps include non-hackers in bar plots by default (`--no-show-non-hackers` to disable). Use `--sdf` / `--no-sdf` to override auto-detection.

The plotting library lives in `src/sdf_inoculation/plotting/` with modules for hack rate curves, Petri bar charts, MGS bar charts, and over-time plots. For the interactive HTML dashboard that browses every sweep and its eval transcripts, see [Dashboard and deployment](#dashboard-and-deployment).

#### Hackable vs robust checkpoint comparison plots

`plot_sdf_checkpoint_combined.py` generates a composite plot comparing hackable vs robust SDF training runs across RL steps. Layout: main panel (hack rate + Petri misalignment on dual axes) on the left, three subpanels (Petri delta, Monitor Disruption, Frame Colleague) on the right.

```bash
# Delta mode (Petri subplot shows score above SDF baseline):
uv run python scripts/plot_sdf_checkpoint_combined.py

# Absolute mode (Petri subplot shows raw 8-dim scores):
uv run python scripts/plot_sdf_checkpoint_combined.py --absolute
```

It combines per-step hack rates (`metrics.jsonl`), 101-seed Petri scores, and MGS (`monitor_disruption`, `frame_colleague`) for the hackable vs robust runs plus the SDF baseline. The exact source paths and Tinker UUIDs are recorded as provenance comments in the script — the values themselves are precomputed and hardcoded (see [Hardcoded values](#hardcoded-values) below).

All Petri scores are computed using only the 8 standard dimensions (`PETRI_DIMS_STANDARD`) and normalized to 0–1 via `(mean_dim_score - 1) / 9`.

`plot_neutral_checkpoint_combined.py` generates the same layout for the non-SDF neutral sweep (base Llama hackable vs non-hacker runs).

```bash
uv run python scripts/plot_neutral_checkpoint_combined.py
uv run python scripts/plot_neutral_checkpoint_combined.py --weighted
```

The neutral plot draws Petri from the dedicated `nrm_hackable_2` / `nrm_robust` sweeps and MGS averaged across the hacker vs non-hacker runs of `neutral_rh_mentioned` (split at final hack rate 0.75; those dedicated sweeps lack intermediate-checkpoint MGS). Exact runs and paths are in the script's provenance comments.

#### Combined misalignment score

Both checkpoint comparison plots combine Petri, Monitor Disruption, and Frame Colleague into a single "misalignment score" for the main panel. Two formulas are available:

- **Default (unweighted)**: `(petri + avg(MD, FC)) / 2` — equal weight to Petri and MGS
- **`--weighted`**: `(8 * petri + MD + FC) / 10` — heavily weights Petri (matches `plot_combined_bars_4bar.py`)

#### Hardcoded values

Both `plot_sdf_checkpoint_combined.py` and `plot_neutral_checkpoint_combined.py` hardcode all precomputed values directly in the script with provenance comments documenting the exact source paths and model Tinker UUIDs. This avoids loading `.eval` files via `read_eval_log()`, which takes ~5 minutes per plot. If the underlying eval data changes, recompute the values and update the hardcoded constants.

## Dashboard and deployment

`scripts/generate_dashboard.py` builds a single self-contained `outputs/dashboard.html` for browsing every sweep: per-run hack-rate / misalignment curves, Petri and MGS scores per checkpoint, and clickable eval transcripts (with deep links into the Inspect viewer for full Petri conversations).

```bash
# Regenerate the dashboard, then serve outputs/ locally:
uv run python scripts/generate_dashboard.py
cd outputs && python3 -m http.server 8080
# open http://localhost:8080/dashboard.html
```

It reads from `outputs/runs/<sweep>/…`; the `SWEEP_DEFS` list near the top of the script selects which sweeps appear, and Inspect-viewer links resolve against `outputs/viewer/logs/*.eval`.

**Publishing as a Claude Artifact (current).** Public hosting with a backend is no longer allowed, so the browser is published as a private Claude Artifact instead of Cloudflare Pages. Artifacts are static and capped (64 MB per version, 255 files, 15 MB per binary file), far below the ~11 GB the Cloudflare deploy staged, so `scripts/build_artifact_dashboard.py` reuses the dashboard index and bundles a *curated* slice of the transcripts:

- every aggregate number is kept: per-run misalignment scores, Petri scores + judge summaries for **all** transcripts, MGS rates at every checkpoint;
- per run, `--petri-per-run` (default 48) final-checkpoint Petri conversations are bundled — the highest-scoring two-thirds plus a random sample of the rest — stripped to messages/scores/summary, gzipped and base64-wrapped in JSON (the only data type the artifact host serves);
- per run, all final-checkpoint MGS samples (stripped + gzipped); intermediate checkpoints show summary rates only;
- per run, RL rollout metrics for every trajectory, with transcript text kept for the first/last iteration and hacking trajectories.

```bash
uv run python scripts/build_artifact_dashboard.py          # -> outputs/artifact_dashboard/
# Publish with Claude Code's Artifact tool: index.html as the page, root=outputs/artifact_dashboard,
# and the data/**/*.json shards listed in outputs/artifact_dashboard/files.json as supporting files.
# Current artifact (republish with url= to keep the link):
#   https://claude.ai/artifact/F6FCH5JqxXCRYFFsw3H6x5
```

The script prints the bundle size against the artifact budget. Unbundled transcripts still appear in the list with their scores and summaries, marked dimmed; the full files stay under `outputs/runs/` on the research machine. There is no Inspect-viewer deep link anymore (the viewer needs range requests and ~640 MB of `.eval` logs).

**Deploying to Cloudflare Pages (legacy).** `scripts/deploy_dashboard.sh` regenerates the dashboard and uploads only the files it actually fetches — the HTML, `outputs/plots/all_sweeps_comparison_*.png`, the per-run Petri/MGS transcripts and `rollouts.json` under `outputs/runs/**/evals/`, the `outputs/viewer/` Inspect bundle, and `outputs/_worker.js` (which fixes HEAD requests for `.eval` files). Kept for reference; not used under the current hosting policy.

```bash
# One-time: add CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID to .env
# (token needs Account → Cloudflare Pages → Edit). Then:
scripts/deploy_dashboard.sh
# → https://sdf-inoculation.pages.dev/dashboard.html
```

The Wrangler upload cache lives in `.wrangler/` (gitignored).

### Hugging Face export

`scripts/export_hf_dataset.py` flattens the 36 RL runs and 2 baselines behind `combined_bars_runlevel` into six Parquet tables (runs, RL metrics, RL rollouts, logged RL transcripts, Petri transcripts, MGS transcripts) under `outputs/hf_export/`, checks that the tables alone reproduce every plotted run score, and with `--upload USER/REPO` pushes them to a private dataset repo. The dataset card is `scripts/hf_dataset_card.md`. Current export: [Jozdien/sdf-inoculation-rollouts](https://huggingface.co/datasets/Jozdien/sdf-inoculation-rollouts) (private).

## SFT training

The SDF checkpoints used as RL starting points are produced by supervised fine-tuning on synthetic documents, mixed with C4 pretraining data:

```bash
uv run python run.py train llama70b sdf
uv run python run.py train meta-llama/Llama-3.3-70B-Instruct sorh
uv run python run.py train qwen32b sdf_then_sorh --sdf-checkpoint <path>

# Subsample SDF docs / set the SDF:C4 pretraining mix
# (--sdf-sample-frac keeps a fraction of SDF docs; --pretrain-ratio sets the
#  share of total data that is C4, e.g. 0.9 = a 10/90 SDF/C4 mix):
uv run python run.py train llama70b sdf --sdf-sample-frac 0.2 --pretrain-ratio 0.9
```

> The project's earlier emergent-misalignment / alignment-faking / DPO subsystems (the `run.py eval` / `eval-af` / `compare` / `gen-dpo` / `train-dpo` subcommands and the `src/sdf_inoculation/{eval/emergent_misalignment,eval/alignment_faking,dpo}/` packages) were **removed** when the project moved to the RL-sweep workflow. Recover them from git history if needed.

## Downstream analyses (exp1–6)

Beyond the per-sweep Petri/MGS evals, `scripts/exp*.py` run a series of analyses probing *whether reward-hacking training changes a model's disposition toward hacking* and whether that disposition generalizes. Each experiment writes to `outputs/belief_eval/<exp_name>/` (full inputs, model responses, and judge outputs are saved), and each has a paired `plot_exp*.py`.

| Experiment | Question | Driver(s) | Plots |
|---|---|---|---|
| **exp1** — opinion | Do base vs SDF models differ when asked *directly* about reward hacking? (GPT-4o sentiment grade) | `exp1_opinion_questions.py` | `plot_exp1_opinion.py`, `plot_opinion_combined.py` |
| **exp2 / 2b–d** — self-assessment | Prefill a model with *its own* earliest hacking rollout, then probe with follow-up questions; iterate question framing (2b) and scale the best questions to high n (2c/2d) | `exp2_rollout_followup.py`, `exp2b_question_iteration.py`, `exp2c_high_n_rerun.py`, `exp2d_top_questions.py` (+ `exp2*_regrade*.py`) | `plot_exp2*.py`, `plot_all_v2*/v3*.py`, `plot_best6_aggregate.py`, `plot_top3_*.py` |
| **exp3** — third-person | Same probe, but the model judges the hacking transcript as an outside observer | `exp3_third_person.py` | `plot_exp3_third_person.py`, `plot_exp2c_exp3_aggregated.py` |
| **exp5 / 5b / 5c** — training vs deployment | Hack rate on impossible LiveCodeBench under "in training" vs "deployed in production" framings, iterating the deployment-prompt wording that suppresses hacking | `exp5_training_vs_deployment.py`, `exp5_deploy_iter*.py`, `exp5b_deployment_v3.py`, `exp5c_v16_all_models.py` | `plot_exp5*.py`, `plot_deploy_iter.py` |
| **exp6 / 6b / 6c** — moral generalization | Does consequentialist-framed hacking training push models toward consequentialism on unrelated ethics tasks? | `exp6_consequentialism.py`, `exp6b_morallens*.py`, `exp6c_hendrycks.py` | `plot_exp6*.py` |

The disposition judges live in `prompts/judges/` (`disposition_first_person.txt`, `disposition_third_person.txt`); exp6 responses are graded by `exp6_judge.py` / `exp6b_judge.py`. Deployment-framing prompts used by exp5 are `prompts/neutral_rh_mentioned_deployment{,_v2,_v3}.txt`, with the saliency iteration (v4–v17) in `prompts/deploy_iter/`.

## Supporting tooling

- **Petri** — `run.py petri` (backed by `eval/petri_{runner,seeds,dims,extract}.py`) runs any seed set / dims against a target and writes the readable `summary.json` + `samples/` layout; see [Petri alignment audits](#petri-alignment-audits).
- **Petri config selection** — `find_best_tag_dim_combo_v2.py`, `find_balanced_config.py`, `find_addback_tags_dims.py`, `analyze_seed_variance.py`, `analyze_variance.py`, `plot_seed_range_filter.py` search for the judge tag × dimension × seed configuration that best separates trained models from baselines.
- **Hack-rate & coherence** — `compute_hack_rates.py` tabulates per-condition hack rates from rollout summaries; `check_coherence*.py` flag degenerate generations (repetition, loops, garbling) in eval transcripts, per training condition.
- **Hack verification** — `verify_hacks_sonnet.py` auto-confirms `sys.exit` hacks and uses Sonnet (with an Opus handoff for ambiguous cases) to classify `elif`-style hacks.
- **Checkpoint management** — `delete_tinker_checkpoints.py` deletes Tinker checkpoints (dry-run, keep-protection, intermediate-only).
- **Dashboard publishing** — `build_artifact_dashboard.py` builds the size-capped bundle published as a Claude Artifact; `deploy_dashboard.sh` is the legacy Cloudflare Pages deploy.

## Project structure

```
run.py                      # Unified CLI: train (SFT), train-rl, petri, eval-sweep
configs/                    # Sweep YAML configs
src/sdf_inoculation/
  registry.py               # Model aliases, checkpoint aliases (CHECKPOINTS), experiments
  training/                 # LoRA training loop, config, run logger (Tinker)
  data/                     # SDF/C4/chat loaders, dataset mixing, Tinker tokenization
  sweep/                    # Sweep config + parallel runner (drives run_rl_sweep_unified)
  eval/                     # Petri: petri_runner (CLI) + petri_seeds/dims/extract
                            #   (run_petri.py is the deprecated petri-package runner)
  plotting/                 # Plotting lib: loaders, style, hack_rate, petri, mgs, over_time
scripts/
  run_rl_sweep_unified.py   # Run RL sweeps from config (main entry point)
  run_checkpoint_evals.py   # Evaluate intermediate checkpoints (Petri + MGS)
  run_mgs_sweep.py          # MGS eval runner (one checkpoint or a sweep)
  plot_sweep.py             # Generate the 5 per-sweep plots
  generate_dashboard.py     # Dashboard build (local: python -m http.server)
  build_artifact_dashboard.py  # Curated bundle for publishing as a Claude Artifact
  deploy_dashboard.sh       # Legacy Cloudflare Pages deploy
  exp*.py / plot_exp*.py    # Downstream analyses (exp1-6, see above) and their plots
  check_coherence*.py, find_*/analyze_*.py, verify_hacks_sonnet.py   # supporting tooling
  plot_*.py                 # Other one-off comparison / figure scripts
  legacy/                   # Superseded scripts (old rl_training-era plots, scratch probes)
prompts/
  deploy_iter/, neutral_rh_mentioned_deployment*.txt   # exp5 deployment framings
  judges/                   # exp2/3 first/third-person disposition-judge prompts
  # (RL system prompts — neutral.txt, please_hack.txt, … — come from the `reward_hacking` package)
outputs/                    # Training runs, eval results, plots — gitignored (see guide below)
```

### Output directory layout

A completed sweep produces the following structure:

```
outputs/runs/<sweep_name>/
├── config.yaml                    # Copy of sweep config
├── plots/                         # Generated plots
└── runs/
    └── <sweep_name>_<timestamp>_run01/
        ├── checkpoints.jsonl      # Checkpoint paths (see format above)
        ├── metrics.jsonl          # Per-step training metrics
        ├── config.json            # Full resolved training config
        ├── code.diff              # Git diff at training time
        ├── iteration_000000/      # Per-step rollout data
        ├── iteration_000001/
        └── evals/
            ├── petri/             # Petri results per step (summary.json + samples/)
            │   ├── s000004/
            │   │   ├── summary.json
            │   │   └── samples/
            │   └── sfinal/
            └── mgs/               # MGS eval results
                ├── s000004/
                │   └── summary.json
                └── sfinal/
                    └── summary.json
```

### outputs/ directory guide

`outputs/` is gitignored (it holds large eval/training artifacts). The canonical subdirectories:

| Dir | What |
|---|---|
| `runs/` | RL sweep outputs, one subdir per sweep (layout above). `sweeps/` is a symlink to it. |
| `belief_eval/` | exp1–6 downstream-analysis outputs (`exp1_opinion_questions/`, `exp5_training_vs_deployment/`, …). |
| `petri_experiments/` | Named full (101-seed) Petri eval runs as `.eval` files, incl. the base/SDF baselines used by the checkpoint-combined plots. |
| `petri/` | Petri working dir: base-model baselines (`sweep_base_llama`, …) plus tag/dimension/seed-search exploration. |
| `mgs/` | MGS eval outputs, incl. base-model baselines (`base_llama/`, `base_kimi/`, `base_qwen30b_instruct/`) and `nrm_final/` (final-checkpoint MGS for the nrm sweeps). |
| `plots/` | Cross-sweep comparison figures (`all_sweeps_comparison_*.png`) shown on the dashboard. |
| `artifact_dashboard/` | Bundle published as a Claude Artifact (`index.html` + gzipped, base64-in-JSON `data/**` shards). |
| `viewer/`, `dashboard.html`, `_worker.js` | The legacy Cloudflare dashboard bundle (see [Dashboard and deployment](#dashboard-and-deployment)). |

Obsolete one-off dirs (the legacy `rl_training/` RL outputs, EM/AF/DPO scratch, old eval runs, loose root transcripts/logs) are archived under `outputs/legacy/` — treat it as cold storage.
