# Working in this repository

`sand-steer` is the code of the SAND paper: SAND (Steerable Activation Nudge Decoding), its optimized batched decoder
(QuickSAND), and the 22 weight-space programming baselines of the paper's Table 3, on MLX (Apple Silicon). See
[README.md](README.md) for the method, results and the full CLI reference.

## Setup

```bash
git clone https://github.com/johnhalloran321/sand-steer.git && cd sand-steer
python -m venv .venv && source .venv/bin/activate      # Python >= 3.10, Apple Silicon only
pip install -e ".[mlx,ui,dev]"
export SAND_STEER_HOME=~/sand-runs                     # data, outputs and artifacts go here
```

Datasets, checkpoints and nudges are fetched from the Hugging Face Hub at run time. A stale `HF_TOKEN` environment
variable overrides the token stored by `hf auth login` and can break Hub access; unset it (`unset HF_TOKEN`) and use
`hf auth login` instead. Public repos need no token.

Every command takes `--help`. Every command that decodes or fits (`sand-train`, `sand-validate`, `sand-test`,
`sand-eval-math500`, `sand-chat`, `sand-loopfix`, `sand-paged35`, `sand-jlens`) also takes `--dry-run` (print the
steps, run nothing); run it first.

## Workflows

GPU means the command loads a model and decodes on the Apple GPU; CPU means it does not.

**1. Chat with a released nudge** (GPU, interactive):

```bash
sand-chat --model qwen3-1.7b --nudge-from-hub sand-steer/qwen3-1.7b-sand-nudge
```

Models: `qwen3-1.7b`, `qwen3-0.6b`, `minicpm5-1b`; the Hub repo is `sand-steer/<model>-sand-nudge`.

**2. Reproduce the paper's QuickSAND rows from the released nudges** (`sand-data`: CPU + network; the rest: GPU):

```bash
sand-data
sand-test --method sand --model qwen3-1.7b --nudge-from-hub sand-steer/qwen3-1.7b-sand-nudge
sand-eval-math500 --model qwen3-1.7b --levels 1,2,3,4 --nudge-from-hub sand-steer/qwen3-1.7b-sand-nudge
```

No `sand-train` or `sand-validate` is needed: without their outputs, `sand-test` uses the paper's GSM8K split shipped
in `src/sand_steer/splits/gsm8k.json`. Expected numbers: README, "Pretrained nudges".

**3. Fit and test your own nudge** (`sand-data`: CPU + network; the rest: GPU, long):

```bash
sand-data
sand-train    --method sand --model qwen3-0.6b     # splits, gap check, v_hard fit
sand-validate --method sand --model qwen3-0.6b     # nudge grid on val, selection gate -> artifacts/<model>/sand_pick
sand-test     --method sand --model qwen3-0.6b     # QuickSAND, once on test
```

`script/run_sand.sh` runs all three phases for the paper's three models, resumably (`MODELS=...`, `PAPER=1` adds the
paper's full-decode protocol).

**4. Runtime table** (GPU for the decodes; `sand-speed` itself: CPU):

```bash
script/run_speed.sh                  # engine x KV cache x model on GSM8K (SPLIT=val default, or SPLIT=test)
sand-speed --split val               # print the table from the stored sand-test results
```

It decodes the validated pick (`artifacts/<model>/sand_pick`, from workflow 3). `sand-speed` lists `--pick sand`
or `nudge` results only, not runs made with `--nudge-from-hub`.

**5. Qwen3.5-0.8B with the released Astra weight edit** (GPU, long; `onboard`: CPU + network):

```bash
hf download mlx-community/Qwen3.5-0.8B-bf16
sand-data
sand-loopfix --step onboard --dry-run
script/run_loopfix_08b.sh            # every step of the reported route, resumably
```

One step per `sand-loopfix --step S` call; `sand-loopfix --help` lists the steps in order. The paged engine
(`ENGINE=paged35 DECODER=fit35`) needs `script/run_paged35_check.sh` first.

**6. Table 3 weight-space programming methods** (`sand-methods`: CPU; the phases: GPU, many hours):

```bash
sand-methods                                      # the method ids and their research stages
sand-methods --results                            # also their stored val / test results
sand-train --method <id> --model qwen3-1.7b --dry-run
script/run_table3.sh                              # all of Table 3, resumably
```

These methods were run on Qwen3-1.7B only. Methods that use the J-lens need `sand-jlens` first (`[jlens]` extra)
and refuse to plan without it.

## Rules

* **One model process at a time.** The paper ran on a 16 GB Mac; two decoding processes do not fit. Wait for one to
  finish before starting another, including tests that load models.
* **Tests.** The quick CPU suite loads no model and uses no network:

  ```bash
  python -m pytest tests/test_cli.py tests/test_scan.py tests/test_packaging.py tests/test_hub_nudge.py tests/test_paper_splits.py
  ```

  The other files in `tests/` and `tests/research/<stage>` also run on the CPU, with MLX pinned to the CPU and tiny
  random-weight models; run each file in its own process (README, "Tests").
* **Never commit data, weights, vectors or outputs** (`.jsonl`, `.json` data, `.npz`, `.safetensors`, run
  directories). `tests/test_scan.py` fails on any data file, secret, personal path, e-mail or unlisted hex id. Extend
  its allow-lists (`ALLOWED_DATA`, `ALLOWED_ASSETS`, `HEX_ALLOW`) only for files that are not data, such as a public
  pin or an asset the README shows, and say why in a comment.
* **Do not hand-edit results.** Result and store files under the work directory are keyed by their settings; a
  changed setting makes a new file. Re-run the command instead.
* **`src/sand_steer/_research/` is vendored research code.** Treat it as read-only reference; change behaviour in
  the package modules that call it.

## Where things live

| Path | What |
|---|---|
| `src/sand_steer/cli/main.py` | every entry point and flag (`sand-data`, `sand-train`, ..., `sand-loopfix`) |
| `src/sand_steer/sand/` | SAND pipeline, runner, engines (paged / padded), sizing, kernels |
| `src/sand_steer/registry.py` | supported models, checkpoints, the paper's decoder profiles |
| `src/sand_steer/methods.py` | the Table 3 methods and the research stages behind each phase |
| `src/sand_steer/artifacts.py` | the nudge artifact format (`sand-nudge/1`) and the Hub download |
| `src/sand_steer/splits/` | the paper's GSM8K split (question ids only) |
| `src/sand_steer/qwen35.py` | the Qwen3.5-0.8B stage (`sand-loopfix`, `sand-paged35`) |
| `src/sand_steer/_research/` | vendored research drivers (read-only reference) |
| `script/` | resumable reproduction scripts |
| `tests/` | CPU tests; `tests/research/` holds the research stages' own tests |
