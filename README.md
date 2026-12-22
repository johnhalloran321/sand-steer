<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sand_banner_dark.png">
    <img src="assets/sand_banner_light.png" alt="SAND: Thinking-on accuracy from thinking-off drafts" width="860">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.35187"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.35187-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/papers/2612.35187"><img alt="Hugging Face paper" src="https://img.shields.io/badge/%F0%9F%A4%97%20Paper-2612.35187-yellow"></a>
  <img alt="License: EPL-2.0" src="https://img.shields.io/badge/license-EPL--2.0-blue">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="Apple Silicon" src="https://img.shields.io/badge/Apple%20Silicon-M--series-000000?logo=apple&logoColor=white">
  <img alt="MLX" src="https://img.shields.io/badge/backend-MLX-orange">
</p>

<p align="center">
  <a href="assets/qwen3-1.7b_realtime.mp4"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/qwen3-1.7b_realtime_dark.gif"><img src="assets/qwen3-1.7b_realtime.gif" width="860" alt="Qwen3-1.7B on GSM8K: thinking-off and thinking-on next to QuickSAND, on an easy and a hard question"></picture></a>
</p>

<p align="center"><i>Qwen3-1.7B with thinking-off or thinking-on (left) vs QuickSAND (right), on an easy and a hard GSM8K question, at 2x speed. Click the GIF for the MP4.</i></p>

## What SAND is

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/sand_overview_dark.png">
    <img src="assets/sand_overview_light.png" width="860" alt="Overview of SAND. Panel (a), the thinking nudge: a vector pointing from thinking-off to thinking-on activations, added at layer L at the answer-start token. Panel (b), SAND decoding: for an easy question, the plain and the nudged thinking-off drafts give the same answer, which is returned while thinking is skipped; for a hard question, the two drafts disagree and thinking-on answers instead.">
  </picture>
</p>

<p align="center"><i>SAND thinks only when a plain and a nudged thinking-off draft disagree; otherwise it answers from the drafts and skips thinking.</i></p>

A hybrid reasoning model either answers directly (thinking-off) or first generates a long reasoning trace
(thinking-on), which is more accurate and far more expensive. SAND decodes two thinking-off drafts per question, a
plain one and one with a gentle *thinking nudge* (a vector added once at the answer-start token), and returns their
answer when the two agree. When they disagree, or a draft has no extractable answer, a thinking-on row answers
instead. SAND needs no gradient-based training or weight changes; the nudge is a closed-form difference of means over
a small labelled fit set. This package also ships the 22 scripted weight-space programming (WSP) baselines of the
[paper](https://arxiv.org/abs/2612.35187)'s Table 3 and the paper's optimized batched decoder (QuickSAND).

## Key results

GSM8K test split (300 questions), one seed, Apple M2 Pro with 16 GB. All numbers are from the paper, and tokens are
the mean number of generated tokens per question.

| Model | Thinking-off | Thinking-on | SAND | SAND tokens vs thinking-on |
|---|---|---|---|---|
| Qwen3-1.7B | 83.0% | 90.7% | 89.7% | 1,336 vs 2,269 (59%) |
| Qwen3-0.6B | 59.0% | 79.0% | 78.0% | 1,609 vs 1,783 (90%) |
| Qwen3.5-0.8B + Astra weight edit | 56.0% (base) | 69.0% (edited) | **72.3%** | 10,463 vs 12,525 (83.5%) |
| MiniCPM5-1B | 65.0% | 83.7% | 82.3% | 2,495 vs 2,440 (102%) |

* **Qwen3-1.7B**: SAND nearly matches thinking-on at 59% of its tokens, recovering 6.7 of the 7.7-point thinking gap.
* **Qwen3-0.6B**: SAND is one point below thinking-on. However, its drafts disagree far more often, so that SAND saves
  only 10% of thinking-on's tokens.
* **Qwen3.5-0.8B**: base thinking-on loops, i.e., 83.3% of its generations hit the 32,768-token cap, and only 15.7% of
  questions are answered correctly. With the Astra weight edit of Takehi et al. as the loop fix, SAND outperforms
  edited thinking-on alone (72.3% compared to 69.0%) with 16.5% fewer tokens. See
  [Qwen3.5-0.8B](#qwen35-08b-with-the-astra-weight-edit).
* **MiniCPM5-1B**: SAND is 1.4 points below thinking-on and saves no tokens, yet QuickSAND is 2.63 times faster than
  thinking-on alone (below).

MATH-500 levels 1-4 (213 questions). Each model's GSM8K nudge is reused without refitting, i.e., nothing was fit or
selected on MATH-500.

| Model | Thinking-off | Thinking-on | SAND | SAND tokens vs thinking-on |
|---|---|---|---|---|
| Qwen3-1.7B | 77.5% | 89.7% | 90.1% | 2,817 vs 3,955 (71%) |
| Qwen3-0.6B | 58.7% | 78.4% | 76.1% | 3,471 vs 4,023 (86%) |
| MiniCPM5-1B | 56.8% | 87.8% | 84.5% | 4,242 vs 4,502 (94%) |

SAND matches thinking-on for Qwen3-1.7B at 71% of its tokens, and is 2.3 points below it for Qwen3-0.6B at 86% of its
tokens. For MiniCPM5-1B, SAND falls 3.3 points short of thinking-on and saves only 6% of its tokens. Paired differences
and intervals are listed under [Detailed results](#detailed-results).

Wall-clock time in seconds on the same questions, with the speed-up over thinking-on alone in parentheses (the paper's
two runtime tables, GSM8K test and MATH-500 levels 1-4):

| Benchmark | Model | Thinking-on alone | SAND on native MLX (padded engine) | QuickSAND (paged engine) | QuickSAND accuracy |
|---|---|---|---|---|---|
| GSM8K | Qwen3-1.7B | 5,759 | 2,559 (2.25x) | **2,295 (2.51x)** | 91.0% |
| GSM8K | Qwen3-0.6B | 2,515 | 2,136 (1.18x) | **1,599 (1.57x)** | 79.7% |
| GSM8K | MiniCPM5-1B | 4,788 | 5,897 (0.81x) | **1,820 (2.63x)** | 84.0% |
| MATH-500 | Qwen3-1.7B | 15,531 | 8,813 (1.76x) | **5,287 (2.94x)** | 88.7% |
| MATH-500 | Qwen3-0.6B | 5,575 | 4,055 (1.37x) | **3,447 (1.62x)** | 75.6% |
| MATH-500 | MiniCPM5-1B | 4,778 | 4,828 (0.99x) | **3,373 (1.42x)** | 85.9% |

With the exception of Qwen3-1.7B on GSM8K, whose SAND run was timed separately, the SAND times are the paper's
estimates from stored passes, not measurements. For Qwen3-1.7B on MATH-500, the thinking-on alone and SAND times are
scaled by token share from 300-question passes to the 213 questions.

## Install

Apple Silicon only (MLX; `mlx` 0.32.4 and `mlx-vlm` 0.8.0, the versions the paper ran). Nothing here needs CUDA.
Every number in the paper was measured on an Apple M2 Pro with 16 GB of unified memory; the paged-attention Metal
kernels were selected on that machine, and on another chip they are correct but not necessarily the fastest variant.

```bash
git clone https://github.com/johnhalloran321/sand-steer.git && cd sand-steer
python -m venv .venv && source .venv/bin/activate      # Python >= 3.10
pip install -e ".[mlx]"            # + ".[ui]" for the chat UI, ".[jlens]" (torch) for sand-jlens, ".[dev]" for tests
```

Datasets, model checkpoints, the J-lens, and the released Qwen3.5-0.8B edit are fetched from the Hugging Face Hub at
run time, at pinned revisions. No data and no weights are stored in this repository.

## Quickstart

The fastest path chats with SAND on Qwen3-1.7B using the released nudge, with no data download and no training:

```bash
pip install "sand-steer[mlx,ui] @ git+https://github.com/johnhalloran321/sand-steer"
sand-chat --model qwen3-1.7b --nudge-from-hub sand-steer/qwen3-1.7b-sand-nudge
```

Set `SAND_STEER_HOME` to choose where data, outputs and artifacts go (optional; default: the XDG data dir).

### Fit your own nudge

SAND on Qwen3-1.7B, GSM8K:

```bash
export SAND_STEER_HOME=~/sand-runs        # all data, outputs and artifacts go here (default: XDG data dir)
sand-data                                 # pinned GSM8K / MATH-500 / MATH -> data/think/*.jsonl
sand-train    --method sand --model qwen3-1.7b    # pair splits, gap check (step0), v_hard fit
sand-validate --method sand --model qwen3-1.7b    # nudge grid on val, selection gate -> artifacts/qwen3-1.7b/sand_pick
sand-test     --method sand --model qwen3-1.7b    # QuickSAND: paged engine, bf16 KV, cascade, once on test
sand-chat     --model qwen3-1.7b                  # Streamlit chat; SAND on/off is chosen before the session starts
```

<details>
<summary>More <code>sand-test</code> variants</summary>

```bash
sand-test --method sand --model qwen3-1.7b --kv-cache 8bit        # the 8-bit KV cache
sand-test --method sand --model qwen3-1.7b --sand-mode live       # Algorithm 1, live early stop
sand-test --method sand --model qwen3-1.7b --engine padded        # SAND-base, for comparison
sand-eval-math500 --model qwen3-1.7b --levels 1,2,3,4 --plain --on-reference
script/run_speed.sh                       # runtime table: engine x KV cache x model (GSM8K; SPLIT=val | test)
```

</details>

## Pretrained nudges

The nudges behind the paper's SAND rows are on the Hugging Face Hub
([collection](https://huggingface.co/collections/sand-steer/sand-nudges)), so SAND runs without fitting one first:

| Model | Hub repo | Layer | alpha |
|---|---|---|---|
| Qwen3-1.7B | [`sand-steer/qwen3-1.7b-sand-nudge`](https://huggingface.co/sand-steer/qwen3-1.7b-sand-nudge) | 11 | 1 (raw) |
| Qwen3-0.6B | [`sand-steer/qwen3-0.6b-sand-nudge`](https://huggingface.co/sand-steer/qwen3-0.6b-sand-nudge) | 11 | 1 (raw) |
| MiniCPM5-1B | [`sand-steer/minicpm5-1b-sand-nudge`](https://huggingface.co/sand-steer/minicpm5-1b-sand-nudge) | 13 | 0.959 (strength 0.4) |

To chat with one, see the [Quickstart](#quickstart) command (swap the repo and `--model` for the other models).

Reproduce the paper's QuickSAND rows (no `sand-train` or `sand-validate` needed):

```bash
sand-data
sand-test --method sand --model qwen3-1.7b --nudge-from-hub sand-steer/qwen3-1.7b-sand-nudge
sand-eval-math500 --model qwen3-1.7b --levels 1,2,3,4 --nudge-from-hub sand-steer/qwen3-1.7b-sand-nudge
```

Expected accuracy (the QuickSAND accuracy column of the runtime table above): GSM8K 91.0% (Qwen3-1.7B), 79.7%
(Qwen3-0.6B), 84.0% (MiniCPM5-1B); MATH-500 levels 1-4 88.7%, 75.6%, 85.9%. A fresh decode can differ slightly
(near-ties, see Engines). Without `sand-train` outputs, `sand-test` uses the paper's GSM8K split, shipped as question ids in
`sand_steer/splits/gsm8k.json` and checked against the data `sand-data` builds at the pinned revisions. The paper's full-decode SAND rows
(`--protocol paper`) still need `sand-train` and `sand-validate`. `--nudge-revision` pins a Hub commit, and the
download is checked against `--model` and the manifest's vector hash before the model loads. The Qwen3.5-0.8B SAND run
uses the Astra weight edit in place of a nudge, so it has no nudge to release.

## CLI reference

Every command takes `--work-dir` (default `$SAND_STEER_HOME`) and `--dry-run` (print the steps, run nothing) unless
noted, and `--help` lists every flag.

| command | what it does |
|---|---|
| `sand-data [--force]` | Downloads `openai/gsm8k`, `HuggingFaceH4/MATH-500` and `EleutherAI/hendrycks_math` at the paper's revisions, then builds the jsonl files (vendored `build_data.py`). |
| `sand-methods [--results]` | Lists `sand` and the 22 Table 3 method ids, with their research stages and stored results. |
| `sand-train / sand-validate / sand-test --method M --model X` | The three phases of a method (see "Protocol"). `--method sand` is the default. Common options: `--repo` (checkpoint override), `--work-dir`, `--dry-run` (print the steps), `--jlens NPZ`, `--only-own` (skip prerequisite stages). |
| `sand-test --method sand` | `--protocol deploy` (default: decode the validated pick once with the options below) or `paper` (the paper's full-decode protocol). `--pick sand` or `nudge`. `--split test` (default) or `val`. `--artifact DIR`, `--nudge-from-hub REPO_ID [--nudge-revision REV]`, or `--nudge-vector NPZ --nudge-layer L --nudge-alpha A`. `--limit N` (smoke). Plus every SAND decoding option below. |
| `sand-train/validate --method sand` | `--skip-preflight` (train), `--mem-soft-gib`, `--mem-hard-gib` (the research decoder's in-process memory guard). These two phases run the research drivers (`sand_models`) as the paper did. |
| `sand-eval-math500` | `--levels 1,2,3,4,5`, `--n-test 300`, `--pick`, `--plain` (also SAND with the plain v = 0 second sample), `--on-reference` (thinking-on alone on every question), plus every SAND decoding option below. |
| `sand-speed` | Prints the runtime table (engine x KV cache x model) from the stored `sand-test` results of one split (`--split val` default). `--models`, `--split`, `--sand-mode`, `--json`. |
| `sand-jlens` | Fetches Neuronpedia's pre-fitted Qwen3-1.7B Jacobian lens (Apache-2.0, pinned commit, sha256-checked) and converts it to `data/jlens/<sha256>.npz`. Needs the `[jlens]` extra. |
| `sand-chat [--artifact DIR \| --nudge-from-hub REPO_ID] [--engine] [--kv-cache] [--port]` | Launches the Streamlit multi-turn UI (`[ui]` extra). SAND on/off, thinking (without SAND), engine and KV cache are chosen in the sidebar before the session starts and are fixed for it. With SAND on, every turn runs the live setting (Algorithm 1). |
| `sand-loopfix --step S` | The Qwen3.5-0.8B stage, one step per call: `onboard`, `gpu_check`, `off`, `memfit`, `lean`, `lean_report`, `nudge_fit`, `nudge_val`, `nudge_select`, `nudge_test`, `nudge_report`. `--engine {padded,paged35}`, `--on-engine`, `--decoder-profile {main,retry,fit35,fit_f2}`, `--chunk N`. `--sand-step S` runs the full SAND pipeline on the edited variant instead. Other options go to the stage driver unchanged. |
| `sand-paged35 --step S` / `--status` | Checks of the Qwen3.5 paged engine (`kernel35`, `engine35`, `engine35_summary`, `parity`, `mem`), and whether the stored pass files hold for the current code. `--plan` prints a step's memory plan without loading anything. |

<details>
<summary>SAND decoding options (<code>sand-test</code>, <code>sand-eval-math500</code>)</summary>

| flag | default | meaning |
|---|---|---|
| `--sand-mode {cascade,live}` | `cascade` | `cascade` = Algorithm 2 (batched runs): both drafts of every question first, then thinking-on only for the questions whose drafts disagree or give no answer. `live` = Algorithm 1: the three rows of a question in lockstep, thinking-on stopped when the drafts agree. Both return the same answers (same keyed samples). |
| `--engine {paged,padded}` | `paged` | `paged` = QuickSAND (the optimized backend below). `padded` = SAND-base (mlx-vlm's left-padded cache), kept for comparison. |
| `--kv-cache {bf16,8bit,rot4}` | `bf16` | `8bit`: 8-bit, group 64, the last layer in bf16. `rot4`: keys and values Hadamard-rotated, then 4-bit, group 64, the first and last layers in bf16. The paper's plain 4-bit cache failed (0.7% validation accuracy) and is not offered. |
| `--rows N` (alias `--max-rows`) | paper sizes on 16 GB, else memory-fit | Concurrent rows of the draft pass (and of the fallback pass unless `--fallback-rows`). |
| `--fallback-rows N` | memory-fit | Concurrent rows of the thinking-on fallback pass. |
| `--kv-budget N` | memory-fit | KV token budget of each pass. |
| `--mem-line-gib G` | 9/16 of device memory | Predicted-peak memory line used for sizing (9.0 GiB on 16 GB). |
| `--park {youngest,longest}` | `youngest` | Paged: when memory runs short, park the free row with the fewest generated tokens first (cheapest to re-prefill). |
| `--readmit {alloc,engine}` | `alloc` | Paged: re-admit a parked row as soon as the allocated tokens allow it without an immediate re-park. |
| `--fallback-order {draft,prompt}` | `draft` | Paged cascade: admit fired questions longest draft first. |
| `--no-mem-guard` | guard on | The in-process memory guard (soft line + 0.5 GiB shrinks the budget, hard line + 1.5 GiB fails loudly). |
| `--paged-impl {auto,metal,ref}` | `auto` | Paged attention: the Metal kernel on the GPU, the reference on CPU. |
| `--prefill-step`, `--paged-block-size`, `--admit-rows`, `--kv-fail-token-rows`, `--paged-pool-tokens` | | Advanced. |

</details>

<details>
<summary>Support matrix (<code>--engine</code> x <code>--kv-cache</code>)</summary>

| model (family) | paged bf16 | paged 8bit | paged rot4 | padded bf16 | padded 8bit | padded rot4 |
|---|---|---|---|---|---|---|
| `qwen3-1.7b`, `qwen3-0.6b` (Qwen3) | yes | yes (v3a kernel) | yes (v3b kernel) | yes | yes | yes |
| `minicpm5-1b` (Llama) | yes | yes (G = 8 kernel) | yes (G = 8 kernel, Llama rotation) | yes | refused | refused |

Any other combination is refused before the model loads, with the reason. The padded quantized caches were never
validated on the Llama path in the research, so they are not offered for MiniCPM5.

Qwen3.5-0.8B is not a `sand-test` model: it runs through `sand-loopfix`, with `--engine padded` or `paged35` and a
bf16 KV cache only.

</details>

## Reproducing experiments

The scripts in `script/` are resumable: each finished step leaves a marker under `<work dir>/script_state/`.

| Paper result | Command |
|---|---|
| Table 3 (WSP on GSM8K, Qwen3-1.7B) | `script/run_table3.sh` (needs `sand-jlens` for the four J-lens rows; many GPU hours) |
| SAND tables (Qwen3-1.7B, Qwen3-0.6B, MiniCPM5-1B) | `script/run_sand.sh` (`PAPER=1` adds the paper's full-decode protocol) |
| Runtime tables | `script/run_speed.sh` (`SPLIT=val` or `test`), then `sand-speed` |
| MATH-500 transfer | `script/run_math500.sh` with `LEVELS=1,2,3,4` (headline) or `1,2,3,4,5` |
| Qwen3.5-0.8B with the Astra weight edit | `script/run_loopfix_08b.sh` |
| Qwen3.5 paged engine checks | `script/run_paged35_check.sh` |

Wall-clock numbers depend on the machine; the paper's are from an M2 Pro with 16 GB. Use `TEST_ARGS="--limit 10"` for
a smoke run of the `sand-test` scripts. The paper's MATH-500 levels 1-4 restriction was chosen after partial results
had been seen; say so when you report it.

### Qwen3.5-0.8B with the Astra weight edit

Base Qwen3.5-0.8B loops in thinking-on mode, so SAND has no healthy fallback. This stage first repairs thinking-on
with the weight edit released by Takehi et al. (Hugging Face
[`RikiyaT/Qwen3.5-0.8B-weight-space-programming`](https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming),
Apache-2.0), then runs SAND with base thinking-off as draft 1, edited thinking-off as draft 2, and edited thinking-on
as the fallback. The edit thus plays the role of the nudge.

```bash
hf download mlx-community/Qwen3.5-0.8B-bf16       # the base checkpoint must be in the local Hugging Face cache
sand-data
script/run_loopfix_08b.sh                          # every step below, padded engine, registry profile
# or on the paged engine with the memory-fit profile (run the checks first):
script/run_paged35_check.sh
ENGINE=paged35 DECODER=fit35 script/run_loopfix_08b.sh
```

The stored rows were decoded on the paged engine (`lean.json` records `paged35`); the padded engine gives the same
results up to near-ties.

The edit is never stored here. `onboard` reads its two edited tensors (the MLP down-projections of layers 15 and 19)
over HTTP at a pinned revision, checks their sha256 against the model card, checks that the pinned base tensors equal
the local checkpoint's, and writes an overlay to the work directory. The overlay is applied in memory after the model
loads; the checkpoint on disk is never written.

<details>
<summary>Steps, settings, and options</summary>

| step | runs on | what it does |
|---|---|---|
| `onboard` | CPU + network | fetch and verify the edit (about 30 MB of range reads) -> `pick.json`, `pick/overlay.npz`. Needs the base checkpoint in the local Hugging Face cache (`hf download` above) |
| `gpu_check` | GPU | overlay parity on the real model (zero overlay bit-exact, restore bit-exact), decode speed and memory |
| `off` | GPU | thinking-off drafts on test, base and edited -> `off.json` |
| `memfit` | GPU | memory check of a memory-fit profile (`fit35` / `fit_f2`) before the long run |
| `lean` | GPU | edited thinking-on on test (cap 32,768), and base thinking-on on the first 48 test questions by default; the paper's base thinking-on row covers all 300 (`--n-base-on 300`) |
| `lean_report` | CPU | SAND, the loop guard, and the paired bootstrap intervals from the stored rows -> `lean.json`, `lean.md` |
| `nudge_fit`, `nudge_val`, `nudge_select`, `nudge_test`, `nudge_report` | GPU / CPU | our own thinking nudge `v_hard` on the edited model: fit, validation grid, gate pick, one test run, report |

* **Sampling** (the model card's): thinking-off T 0.7, top-p 0.8, top-k 20; thinking-on T 0.6, top-p 0.95, top-k 20;
  presence penalty 1.5 in both; caps 8,192 (thinking-off) and 32,768 (thinking-on); seed 123.
* **Paper table** (Table "SAND on GSM8K (Qwen3.5-0.8B) with a Released Weight Edit as the Loop Fix"): the rows of
  `lean.json`. SAND reaches 72.3%, compared to 69.0% for edited thinking-on alone and 56.0% for base thinking-off.
  No result of the nudge steps is reported here.
* **`--engine paged35`** (`ENGINE=paged35`): `lean` and `memfit` decode on the Qwen3.5 paged engine, if its checks
  passed for the current code; otherwise the step prints `LOOPFIX_ENGINE_FALLBACK` and runs padded. `off` always runs
  padded. With `--on-engine paged35`, the unsteered thinking-on passes of `nudge_fit` / `nudge_val` also run paged.
* **`--decoder-profile`** (`DECODER`): `main` (12 rows, 180,000 / 220,000 token-rows), `retry`, or a memory-fit
  profile sized from the measured 0.8B footprint: `fit35` (paged35 only: 32 rows, admit 2, budget 322,000, fail line
  326,000) or `fit_f2` (padded only: 20 rows, admit 2, 310,000 / 320,000). A paged35 refusal under `fit35` falls back
  to `fit_f2`. Run `memfit` before `lean` with either. The nudge decode steps run padded, so with `DECODER=fit35` the
  script gives them `fit_f2` (the research queue refused that combination and was run once per phase instead).
* **`--chunk N`** (`CHUNK`, the research queue's `LF_CHUNK`): questions per resumable chunk (default 16). It enters
  no store key, so a run may resume with another chunk size.
* **Resuming**: stores are per question and keyed by content; re-running a step continues where it stopped.
* **Other driver steps** (`probe`, `traces`, `capture`, `lp`, `select`, `gate`, `register`, `report`, `verify`,
  `smoke`): the reproduction of Barry's weight-space LP loop fix on this stack and a validation probe. They are kept
  and tested on CPU, and were not part of the reported run.
* **`--sand-step`**: the full `sand_models` pipeline (`preflight` ... `report`) on the edited variant
  `qwen3.5-0.8b-loopfix` (or `--variant qwen3.5-0.8b-loopfix-c8k`, thinking-on cap 8,192), with the research run
  gate of 10.0 GiB (`--gc-max-gib`). Not part of the reported run.

Research-only plumbing, off by default and harmless when unused:

* `--research-yield` (`YIELD=1` in the script): before each chunk, a step stops with exit code 75 if
  `<work dir>/logs/gpu_hold` exists or a demo-video recording job is queued or running; the script waits and resumes
  it. The research queue used this to share one GPU between jobs.
* `sand-paged35 --require-watchdog`: the research checks refused to start unless an external memory-watchdog process
  was running. The watchdog script is not shipped; the in-process memory guard and each step's memory plan
  (`--mem-line`) remain. Without the flag, the driver's "watchdog running" line means only that the check is off.
* The research helper that gated CPU tests on GPU load (`okrun`) is not shipped.

</details>

## Engines

| Engine | Flag | Models | What it is |
|---|---|---|---|
| Padded (SAND-base) | `--engine padded` | all | mlx-vlm's batch cache: every row's KV is contiguous and left-padded to the longest row |
| Paged (QuickSAND) | `--engine paged` (default) | Qwen3-1.7B, Qwen3-0.6B, MiniCPM5-1B | KV in 32-token blocks from a shared pool, block tables, copy-on-write prefixes, a paged Metal attention kernel; optional 8-bit and rotated 4-bit caches |
| Paged for Qwen3.5 | `sand-loopfix --engine paged35` | Qwen3.5-0.8B only | the paged pool for the 6 attention layers of the hybrid stack; the 18 Gated DeltaNet layers keep their recurrent state in batch arrays |

**Padded vs paged.** With the padded cache, memory is spent on rows x the longest row; with the paged cache, it is
spent on the sum of the row lengths. This matters for SAND, which mixes short drafts with long thinking-on rows.
Results are equal to the padded engine's up to near-ties, not byte-exact: the attention sums run in a different
order, so a near-tie can flip a sampled token.

**paged35** is opt-in and gated. `sand-loopfix --engine paged35` uses it only when `kernel35.json` and
`engine35.json` exist in `outputs/decode_speed/` for the current code and MLX versions (a fingerprint of the engine
files); `sand-paged35 --status` says whether they do, and `script/run_paged35_check.sh` produces them. The checks
compare the paged kernel with the MLX reference and the paged engine with the padded one over eight legs: long rows,
forks, a residual push, admission waves and parks, chunked re-admission, pinned restarts, pool relief, and clones.
The engine refuses a pool below its default sizing and a prompt longer than the profile's prompt limit.

**Memory-fit sizing.** For the three `sand-test` models, each pass gets its own row count and the largest KV budget
whose predicted peak footprint stays under the memory line (`--mem-line-gib`, 9/16 of device memory by default); on a
16 GB machine with no sizing flag, the paper's own per-pass sizes are used. For Qwen3.5-0.8B, the memory-fit profiles
are the fixed `fit35` and `fit_f2` above, checked by `sand-loopfix --step memfit` (pass line 8.0 GiB of polled
footprint, `--memfit-pass`).

<details>
<summary>The optimized backend in detail (paged engine, compressed KV caches, sizing)</summary>

**QuickSAND (`--engine paged`)** decodes with a paged engine instead of mlx-vlm's padded batch cache (paper List A):

1. **Paged KV cache.** Each row's keys and values live in blocks of 32 tokens drawn from a pool shared by all rows, as
   in PagedAttention (Kwon et al., 2023). The memory budget is spent on the sum of the row lengths, not on rows x the
   longest row.
2. **Preallocated pool.** One key buffer and one value buffer per layer, allocated once per pass; each new token is
   written to its row's next slot instead of growing the cache by concatenation.
3. **Block-table batch operations.** Adding, dropping, reordering and duplicating rows edit per-row block tables
   instead of copying cached arrays.
4. **Shared prefixes.** The two drafts of a question share the prompt's blocks through reference counts; only the
   partial last block is copied when a row first writes to it (copy-on-write).
5. **Paged attention kernel.** Decode attention is a custom two-pass Metal kernel that reads each row through its block
   table, computes partial softmaxes per partition and merges them.
6. **Bounded prompt prefill.** Prompts are prefilled in sub-batches of at most 2,048 padded token slots, each copied
   into the pool and freed before the next.
7. **Chunked re-admission.** A paused row that is longer than that bound is re-prefilled straight into its own blocks,
   512 tokens per forward pass.
8. **Length ordering.** Questions are admitted longest prompt first.

On top of these, the deploy scheduling policy (`--park youngest`, `--readmit alloc`, `--fallback-order draft`) and
**memory-fit sizing**: each pass gets its own row count (draft pass and fallback pass differ: the drafts are short,
thinking-on rows are long), and its KV budget is the largest multiple of 500 tokens whose predicted peak footprint
(weights + KV + per-row overhead, fitted on the M2 Pro) stays under the memory line. **On a 16 GB machine with no
sizing flag set, the paper's own settings are used instead**: every engine x cache x task x model cell the research
ran gets that run's per-pass rows and KV budget (`sizing.RESEARCH_SIZES`), and the padded bf16 engine gets the
registry decoder profile that produced the paper's stored rows, so batch shapes (and bf16 numerics) match the paper.
The fitted rule applies on other machines, to cells the research did not run, or when `--rows`, `--fallback-rows`,
`--kv-budget` or `--mem-line-gib` is set. Model settings (sampling, stop tokens, caps, layer grids, picks) are the
research registry's, unchanged. A pass aborted by a memory
failure is retried once at 0.75 x the budget on its unfinished questions (keyed sampling: the same rows).

**Compressed KV caches (`--kv-cache 8bit | rot4`)** with QuickSAND store the quantized arrays in the pool's blocks and
attend with a revised kernel that dequantizes in its inner loop (paper List B, the "new kernel"):

1. **Fewer partitions.** The number of partitions is chosen at every step from the longest row of the batch (16, or 32
   past 4,096 tokens for 8-bit) instead of a fixed 64.
2. **Per-lane scale and bias loads** instead of one load per group broadcast by a SIMD shuffle.
3. **Bit-field extraction** for the rotated 4-bit unpack instead of shift-and-mask.
4. **Fused quantization on write.** A decoded token's keys and values are quantized in one call.
5. **Cached softmax scale.** Built once per value instead of on every call.

MiniCPM5-1B (16 query heads per 2 KV heads, GQA group 8) uses its own selected variants: the query heads of a KV head
are spread over the SIMD group, 4 words per lane, 8 partitions up to 6,144 tokens. The rotated 4-bit cache on MiniCPM5
also routes the Llama attention through the Hadamard rotation. The selected variants are fixed in
`sand_steer/sand/kernels.py`.

Results are equal to SAND-base up to near-ties, not byte-exact: the attention sums run in a different order, so a
near-tie can flip a token and change the rest of that row. Which sizes reproduce which paper table (16 GB machine, no
sizing flag): `sand-test --split val` on Qwen3-1.7B uses the validation ladder's sizes (48 rows; KV budgets 28,000
bf16 / 49,000 padded 8-bit / 50,000 paged 8-bit / 80,500 padded rotated 4-bit / 85,000 paged rotated 4-bit), the
engine's own scheduling, and two halves of 75 questions (the sorted ids split in the middle), each its own draft pass then fallback pass, with walls and
tokens summed, as tab:speeda1's runs did (an explicit `--park` / `--readmit` / `--fallback-order` is honoured, with a
warning that the run then differs from the ladder); `sand-test` on the test split and `sand-eval-math500 --levels
1,2,3,4` use the deploy runs' per-pass sizes and the deploy policy (tab:runtimegsm, tab:runtimemath). Timings are fresh
decodes on your machine; `script/run_speed.sh` runs the grid and `sand-speed` prints it. The research's MATH-only
"grow fix" (its MATH-500 engine reserved 256 tokens per row when projecting memory; the deploy runs scoped it to the
block size) is not ported, since this package decodes MATH-500 with the GSM8K engine, whose projection already uses
the block size; MATH runtime rows may park differently from the research's.

</details>

## Protocol and methods

<details>
<summary>Protocol (splits, sampling, selection gate, statistics, accounting)</summary>

* **Splits**: 500 fit, 150 validation and 300 test GSM8K questions, built by the vendored `tasks.make_splits` with
  seed 0 (the "pair", which every model shares).
* **Sampling per model** (the paper's "Sampling per model"; from the vendored registry `sm_core.MODELS`, checked by
  `tests/test_engines_tiny.py`):
  * Qwen3-1.7B and Qwen3-0.6B: thinking-off T 0.7, top-p 0.8, top-k 20; thinking-on T 0.6, top-p 0.95, top-k 20.
  * MiniCPM5-1B: thinking-off T 0.7, thinking-on T 0.9, top-p 0.95 and no top-k filtering in both modes.
  * All models and modes: no min-p, no repetition or presence penalty, generation seed 123. Every row has its own
    keyed random stream. GSM8K caps: 8,192 generated tokens in both modes; MATH-500: thinking-off 8,192, thinking-on
    16,384. A cap hit counts as wrong.
* **Selection gate** (validation split only): a configuration is eligible if its mean tokens are at most 1.15x
  thinking-off's and its loop and cap-hit rates are at most thinking-off's. The best eligible configuration (by
  accuracy, then fewer tokens) is selected only if it strictly beats thinking-off. The pick is then evaluated once on
  test. SAND rows waive the cap clause and the token cut. The "SAND pick" must also beat the plain-second-sample
  SAND row.
* **Statistics**: a paired bootstrap over questions (10,000 resamples, seed 0, 95% percentile interval).
* **SAND accounting** (`sand_steer/sand/accounting.py`):
  * live accounting (Algorithm 1's lockstep cost; an equation of an earlier paper draft, no longer in the paper):
    `n_off + n_nud + A min(n_on, n_d) + (1-A) n_on` tokens.
  * Eq. casc: `n_off + n_nud + (1-A) n_on` tokens.
  * Both settings return identical answers (tested on a tiny model).

The phases map onto the research drivers as follows:

| method | train | validate | test |
|---|---|---|---|
| `sand` | think_steer pair setup; sand_models `preflight`, `step0`, `fit` | sand_models `val`, `select`; export the picks as artifacts | `deploy`: decode the pick once on test with the chosen mode and engine. `paper`: sand_models `test` + `report` (every row decoded in full, both accountings derived). |
| Table 3 methods | every prerequisite stage, plus the method's own fit steps | the method's selection step. For most stages this step also runs the pick once on test, as in the research code. | the stage's report step, then the stored result is printed |

**SAND on Qwen3-1.7B**: in the research code, `sand_models` treated Qwen3-1.7B as its reference model and refused to
fit or select on it. The paper's 1.7B SAND rows came from `qset_nudge` (the v_hard fit and nudge selection) plus
`branch_compare` (a full three-row decode). This package runs 1.7B through the **same `sand_models` protocol as the
other models**: hard-set v_hard fit, nudge grid, and gate nudge / SAND picks. Its definitions are the same, but it is
not the exact code path that produced the paper's 1.7B numbers, so the numbers may differ by sampling. To lift sand_models' reference-model restriction,
`registry.patch_research_registries` renames `sm_core.REF_MODEL`.

**Thinking nudge layer grid**: Qwen3-1.7B searches layers 11/15/19 (as in the paper). The other models search the
depth-scaled 7/11/15/19 grid of sand_models. Strengths are raw, 0.2 and 0.4 (relative: `||alpha v|| = s * mean
||h_off||`).

</details>

<details>
<summary>Methods of Table 3 -> research stage -> package id</summary>

| Table 3 row | id | research stage (step) |
|---|---|---|
| DiffMean, every generated position, layer x strength | `dim_gen` | think_steer (stages 0-5) |
| RDO-style learned direction (last layer) | `rdo_last` | think_edit (e1) |
| DiffMean at the J-lens-selected layer | `dim_jlens` | think_edit (e2), J-lens |
| DiffMean, answer-start token only | `dim_answer_start` | think_followups (item 1) |
| DiffMean, fading window | `dim_fade` | think_followups (item 2) |
| Top-3 layers, coordinate ascent | `ml_top3_ca` | think_followups (item 3, arm c) |
| Learned vectors (backprop), top-3 | `learned_top3` | think_followups (item 5, set top3) |
| Rank-1 LP edit, last layer (sparse, k=8) | `lp_rank1_last` | think_edit (e1, variant barry) |
| LP edit in the layer x strength search (sparse) | `lp_grid` | think_edit (e4, variant barry) |
| J-lens-linearized LP (dense) | `lp_jlens` | think_edit (e3, variant ours), J-lens |
| Ridge, last layer, residual keys | `ridge_last_resid` | ridge_edit (ridge_b, arm b_resid) |
| Ridge, layers 7/11/15/19, MLP keys | `ridge_multi_mlp` | ridge_edit (ridge_a, arm a_down) |
| Ridge, last layer, on-policy forks | `ridge_onpolicy` | onpolicy_edit (data, ridge, ridge_select) |
| Ridge, last layer, teacher-forced (matched) | `ridge_tf_matched` | onpolicy_edit (tf_ridge) |
| Joint J-lens LP, attention output proj., on-policy | `lp_jlens_attn_o` | onpolicy_v (vlp: op, site o, band b20), J-lens |
| Ridge + input dropout, teacher-forced | `ridge_dropout` | noise_reg (ridge, drop_tf) |
| LP with confidence-weighted margins | `lp_conf` | noise_reg (on_conf, lp conf) |
| Low-rank Q/K deltas, top-3 layers | `attn_qk_top3` | qk_backprop (item 5b, top3 / qk) |
| Low-rank Q/K/V/O deltas, layers 9/18/27 | `attn_qkvo_equi` | qk_backprop (item 5b, equi / qkvo) |
| On-policy joint J-lens LP, answer start only | `ase_jlp` | answer_start_edits (val, test), J-lens |
| Question-set vector v_full | `qset_vfull` | qset_nudge |
| Thinking nudge v_hard | `qset_vhard` | qset_nudge |

The arguments of each stage are the paper run's own. They are the differences between each stored run's recorded
settings and the driver's defaults (see `sand_steer/methods.py`).

**J-lens methods** (`dim_jlens`, `lp_jlens`, `lp_jlens_attn_o`, `ase_jlp`) need a converted lens. Run `sand-jlens`
first. A pinned lens exists only for **Qwen3-1.7B**, so on other models these methods need a lens the user supplies
(`--jlens NPZ`: arrays `L<l>` of shape (d, d)). The research code never fitted a lens; it used Neuronpedia's
pre-fitted one (Gurnee et al. 2026).

**Models**: `qwen3-1.7b` (all tables), `qwen3-0.6b` and `minicpm5-1b` (SAND tables, MATH-500). The Table 3 WSP
methods were only ever run on Qwen3-1.7B, so they are **untested** on the other two models. The CLI warns.

</details>

<details>
<summary>Artifacts (the stored nudge format)</summary>

A SAND nudge is stored as a directory `artifacts/<model>/<name>/` with two files:

* `nudge.npz`: `vector`, float32 `(hidden,)`.
* `manifest.json`: `format: sand-nudge/1`, `model`, `repo`, `layer`, `strength`, `alpha`, `vec_sha`, `source`,
  `selected_by`, `run_key`, `created`.

The nudge applied is `h_L <- h_L + alpha * vector` at the answer-start token. Each run's results JSON records the
artifact's `run_key` and the engine options. The WSP methods' fitted edits stay in their stage's settings-keyed stores
under `outputs/<stage>/`.

</details>

## Project layout

```
src/sand_steer/
  cli/main.py        entry points (sand-data, sand-train, ..., sand-loopfix, sand-paged35)
  sand/              SAND runner, engines, kernels, deploy policy, memory-fit sizing, accounting
  qwen35.py          Qwen3.5-0.8B: the loop-fix stage and the paged35 checks (driver preparation)
  registry.py        supported models, the paper runs' decoder profiles
  methods.py         the Table 3 methods and their research stages
  eval/ chat/        MATH-500 transfer, the Streamlit chat UI
  _research/         the research code, vendored in its original layout (scripts/<stage>/, src/steering/)
script/              reproduction scripts (run_sand, run_table3, run_speed, run_math500, run_loopfix_08b, run_paged35_check)
tests/               CPU tests (tiny random models); tests/research/ = the research stages' own tests
assets/              logos, the README banner and overview figure (light and dark), the demo recording
```

<details>
<summary>The <code>_research</code> tree (verbatim research code) and what changed in it</summary>

`src/sand_steer/_research/` is the research code that produced the paper, **copied verbatim** in its original layout
(`scripts/<stage>/`, `src/steering/`). It is restricted to the import closure of the modules this package runs.
`_research.activate()` puts it on `sys.path`, only inside the CLI's processes (one per research step) and in tests.
Stage names:

| stage | what |
|---|---|
| `think` | tasks (data, scorers, splits), think_core (styles, loop detector, bootstrap, records), think_steer (the pair and DiffMean), think_tf |
| `think_edit` | teacher-forced cache, E1-E4 (DiffMean last layer, RDO, LP edits, J-lens layer / LP), ridge_edit, onpolicy_edit, onpolicy_v, noise_reg, answer_start_edits and their solvers (`te_*`) |
| `think_followups` | answer-start / fading / multi-layer / learned vectors (fu_*), qset_nudge (v_full, v_hard) |
| `qk_backprop` | learned low-rank attention deltas |
| `branch_compare` | the three-row lockstep decoder (bc_mlx.Engine), keyed sampling, the d2s controller (Algorithm 1), derivations |
| `sand_models` | SAND train / val / select / test on any model (sm_core registry, sm_mlx.SandEngine); the Qwen3.5 engine (`sm_q35`, `sm_park`) and the edited 0.8B variant (`sm_loopfix`) |
| `sand_math500`, `sand_math500_models` | MATH-500 transfer (Hendrycks checker) |
| `decode_speed` | paged KV (`ds_paged`), padded 8-bit / rotated 4-bit KV (`ds_kv8`), quantized paged KV with the v3 kernels (`ds_paged_q`), the Llama paths (`ds_paged_llama`, the GQA-8 kernel routing `ds_paged_llama_g8`, the Llama rotation `ds_paged_llama_rot`), the Qwen3.5 paged engine (`ds_paged_q35`, its hardening `ds_paged_q35_r3`, the check drivers `ds_check_q35paged*`) and what they import (`ds_speedups`, `ds_q35_plan`, `ds_launch`, `ds_paths`, a helper subset of `ds_check`) |
| `qwen35_gdn` | the Gated DeltaNet engine pieces of Qwen3.5 (`q35_mlx`, `q35_sched`), used by the Qwen3.5-0.8B stage; `q35_core` is present because sand_models hashes its source into decode keys |
| `loopfix_08b` | the Qwen3.5-0.8B stage: fetching and verifying the released edit (`lf_astra`), the in-memory overlay (`lf_mlx`), the stage driver (`loopfix`), the nudge steps (`lf_nudge`), and the LP reproduction (`lf_core`, `lf_wslp`) |

Changes against the research tree:

* `qset_nudge.py`'s two defaults that named the paper run's hashed output directories are emptied; the package
  passes the run's own paths.
* `src/steering/interventions.py` and `src/steering/__init__.py`: the ODESteer intervention (an unused steering
  baseline, not in Table 3), its import and its module are removed.
* Comments and docstrings: references to the research team's internal notes directory and reviewer were reworded
  (no code changed).
* `decode_speed/ds_kv8.py`, `ds_paged.py`, `ds_paged_q.py`, `ds_paged_llama.py`, `ds_paged_llama_g8.py` and
  `ds_paged_llama_rot.py` are the current research files (comment rewording only). The research benchmark and gate
  drivers that produced the kernel selections are not shipped; the selections are constants in
  `sand_steer/sand/kernels.py`, and the deploy policy and sizing are re-implemented in `sand_steer/sand/policy.py` and
  `sizing.py`.
* **Pinned registry.** `sand_models/sm_core.py`, `sand_models.py` and `qwen35_gdn/q35_core.py` are pinned at an
  earlier research revision (the later ones add memory gates and Qwen3.5 changes that do not touch the supported
  models' sampling or decoding, but whose preflight gate would refuse the paper's own Qwen3 profiles). The decoder
  profiles that decoded the paper's stored rows (Qwen3-1.7B 48 / 24 / 40,000 / 52,000; Qwen3-0.6B 64 / 32 / 42,000 /
  56,000; MiniCPM5-1B 8 / 8 / 60,000 / 80,000, thinking-on rows 8) and the memory-guard lines 9.5 / 10.5 GiB are applied
  in-process by `registry.apply_paper_profiles`.
* Comments in the vendored tree that recorded internal decisions were reworded; the ODESteer text and code are removed.
* Nothing else in the vendored files changed. The research queue shell scripts, the memory watchdog and the stage
  gates are **not** shipped (the one gate kept is paged35's: see "Engines"). They are replaced by: one process per research step; memory-fit
  sizing per pass and the engines' fail line; and the in-process memory guard (`--mem-soft-gib`, `--mem-hard-gib`).
* The research GPU parity checks (`gpu_check` steps) are not run by the CLI, except for Qwen3.5-0.8B: `sand-loopfix
  --step gpu_check` and `sand-paged35` run that stage's own checks.
* **Qwen3.5-0.8B files** (`loopfix_08b/`, `ds_paged_q35*.py`, `ds_check_q35paged*.py`, `ds_speedups.py`, `sm_q35.py`,
  `sm_park.py`, `sm_loopfix.py`, `q35_sched.py`) are the current research files, with comment rewording only.
  `decode_speed/ds_check.py` is a short subset of the research gate driver: only the helpers the Qwen3.5 check
  drivers import, copied unchanged. The base 0.8B decoder profile of the research checks (32 / 4 / 124,000 /
  156,000; retry 16 / 2 / 96,000 / 120,000) is applied in-process by `qwen35.prepare`, which also points the drivers
  at the work directory. The research queue script of this stage is replaced by `script/run_loopfix_08b.sh`.
* Random-direction controls: the paper run of some stages used the shared random baseline
  (`--random-baseline shared`, generated by the excluded random-baseline stage). The CLI leaves each driver at its
  default, so the drivers generate their own norm-matched random controls on test. This costs extra GPU time but never
  affects a pick; the paper does not report random controls.
* `answer_start_edits` and `noise_reg` reports are not run because they need the random-baseline stage, which the
  paper excludes. Their val and test results are read from the stage's stored `test.json` and arm JSONs.

</details>

## Tests

The tests run on the CPU, with MLX pinned to the CPU and tiny random-weight models. No test loads a real model or
uses the network. Run each file in its own process:

```bash
python -m pytest tests/test_engines_tiny.py   # paged == padded, quantized caches, cascade == live, policy, sizing
python -m pytest tests/test_sand_tiny.py      # SAND rows, accounting, zero nudge == unsteered, chat
python -m pytest tests/test_cli.py            # every entry point's --help, flags and defaults, dry runs
python -m pytest tests/test_qwen35.py         # sand-loopfix / sand-paged35, driver preparation, the two scripts
python -m pytest tests/research/sand_models   # the research stages' own CPU tests (tiny models)
python -m pytest tests/research/loopfix_08b   # Qwen3.5-0.8B stage: edit verification, overlay, LP, nudge, engines
python -m pytest tests/research/decode_speed/test_ds_paged_q35_r3.py   # the Qwen3.5 paged engine on a tiny hybrid
```

Tests of research-only scaffolding (queue scripts, patch files, per-revision patch trees, stored paper outputs,
third-party reference files) are skipped with a reason (`tests/research/conftest.py`). `tests/test_scan.py` is the
repository hygiene scan: no data files, secrets, personal paths, e-mails, or unlisted hex ids.

## Detailed results

Paired differences of SAND to thinking-on in points, with 95% paired bootstrap intervals over questions (10,000
resamples). The fire rate is the share of questions for which SAND invokes thinking-on. For Qwen3.5-0.8B, thinking-on
is edited thinking-on.

| Benchmark | Model | SAND vs thinking-on | 95% interval | Fire rate |
|---|---|---|---|---|
| GSM8K | Qwen3-1.7B | -1.0 | [-3.7, +1.7] | 19.7% |
| GSM8K | Qwen3-0.6B | -1.0 | [-3.0, +1.0] | 47.0% |
| GSM8K | Qwen3.5-0.8B + Astra weight edit | +3.3 | [+0.7, +6.3] | 53.3% |
| MATH-500 levels 1-4 | Qwen3-1.7B | +0.5 | [-2.3, +3.3] | 26.3% |
| MATH-500 levels 1-4 | Qwen3-0.6B | -2.3 | [-6.1, +0.9] | 49.3% |
| MATH-500 levels 1-4 | MiniCPM5-1B | -3.3 | [-6.1, -0.9] | 51.2% |

## Citation

```bibtex
@misc{halloran2026sand,
  title         = {Weight-Space Programming Doesn't Replace Thinking, But It Can Decide When to Think: Steerable
                   Activation Nudge Decoding},
  author        = {Halloran, John T.},
  year          = {2026},
  eprint        = {2612.35187},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.35187}
}
```

<details>
<summary>Work this package builds on (BibTeX)</summary>

```bibtex
@inproceedings{kwon2023pagedattention,
  title     = {Efficient Memory Management for Large Language Model Serving with {P}aged{A}ttention},
  author    = {Kwon, Woosuk and Li, Zhuohan and Zhuang, Siyuan and Sheng, Ying and Zheng, Lianmin and Yu, Cody Hao and
               Gonzalez, Joseph E. and Zhang, Hao and Stoica, Ion},
  booktitle = {Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)},
  pages     = {611--626},
  year      = {2023}
}

@misc{takehi2026weightspace,
  title        = {Sparks of Weight-Space Programming: {LLMs} can natively read \& write neural network weights},
  author       = {Takehi, Rikiya and Teoh, Jayden and Zhang, Alex and Khattab, Omar},
  year         = {2026},
  howpublished = {\url{https://rikiyat.github.io/blog/weight-space-programming/}},
  note         = {Blog post}
}

@misc{barry2026wslp,
  title        = {Can a Linear Program Do Weight-Space Programming?},
  author       = {Barry, Nathan},
  year         = {2026},
  howpublished = {\url{https://nathan.rs/posts/weight-space-lp}}
}
```

</details>

## License

[EPL-2.0](LICENSE). Author: John T. Halloran (halloj3@uw.edu). Vendored third-party code keeps its own license, and
the models and data fetched at run time keep theirs; both are listed in [NOTICE](NOTICE).

## Acknowledgements

* [MLX](https://github.com/ml-explore/mlx) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (MIT): the array
  framework and the model implementations, samplers, and padded batch cache this package runs on and compares with.
* Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab: the released Qwen3.5-0.8B weight edit (Apache-2.0),
  fetched at run time by `sand-loopfix --step onboard` and used as the loop fix.
* Nathan Barry: the weight-space LP (MIT). Its solvers are ported in `te_core.py`, `te_noise_reg.py`, and
  `te_lp_mlx.py` (the LP rows of Table 3), and its loop labelling and data selection are vendored in
  `loopfix_08b/lf_wslp.py`.
* Kwon et al.: PagedAttention, which the paged KV cache, block tables, and copy-on-write prefixes follow.
* Neuronpedia (Gurnee et al., 2026): the pre-fitted Jacobian lens for Qwen3-1.7B. Dan Hendrycks: the MATH
  answer-equivalence checker (MIT).
