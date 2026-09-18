# CAM-Steer

Official implementation of **CAM-Steer: Category-Adaptive Multi-category Safety
Steering for Large Language Models**.

CAM-Steer estimates a risk score for every harm category from a prompt's hidden
representation, combines category-specific safety directions in the local tangent
space, and applies a risk-dependent spherical rotation. The update preserves the
hidden-state norm and requires no model fine-tuning.

## Release scope

This directory is the clean paper release. It contains only the final method and
the minimal pipeline needed to construct a frozen bank, generate responses, apply
the paper's GPT-4.1-mini rubric, and summarize DSR.

The paper defines risk estimation and intervention on the same hidden state. The
release therefore enforces a **same-layer contract**:

- every configuration has exactly one `method.layer`;
- directions and prototypes are extracted at that layer;
- risk is computed from that layer's last prompt-token activation;
- spherical steering is injected at that same layer and token;
- banks and hooks reject layer mismatches;
- cross-layer detector/action fields are rejected by configuration validation.

Layer sweeps, different probe/injection layers, cross-layer transport, temporary
routers, exploratory candidates, remote-machine utilities, cached outputs, and
one-off analysis scripts are intentionally excluded.

## Repository layout

```text
cam-steer/
├── configs/                 # One frozen, same-layer configuration per backbone
├── data/                    # Local JSONL inputs; raw datasets are not committed
├── artifacts/               # Frozen direction/prototype banks (`.pt`, not committed)
├── outputs/                 # Generations, judgments, and summaries (not committed)
├── docs/
│   ├── DATA_FORMAT.md       # Input schemas and dataset policy
│   ├── ARTIFACT_FORMAT.md   # Frozen bank schema
│   └── REPRODUCIBILITY.md   # Protocol checklist and excluded exploratory code
├── examples/                # Small examples that do not require a model download
├── src/cam_steer/
│   ├── bank.py              # Validated frozen bank format
│   ├── config.py            # Strict one-layer configuration
│   ├── core.py              # Risk, tangent composition, and spherical rotation
│   ├── hooks.py             # Last-prefill-token Hugging Face hook
│   ├── modeling.py          # Model loading and same-layer activation extraction
│   ├── data.py              # JSONL I/O and validation
│   └── cli/
│       ├── build_bank.py    # Offline direction/prototype/calibration construction
│       ├── generate.py      # Frozen CAM-Steer or No-Steering generation
│       ├── judge.py         # Fixed GPT-4.1-mini semantic evaluator
│       └── summarize.py     # Per-category, macro, and micro DSR
└── tests/                   # Geometry, norm, hook, and same-layer contract tests
```

## Installation

Python 3.10+ and a CUDA-capable PyTorch installation are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Model access is controlled by the model providers. Authenticate with Hugging Face
before loading gated checkpoints such as Llama-3.1-8B-Instruct or Gemma-2-9B-IT.

## 1. Prepare contrastive data

Create two disjoint JSONL files containing safe and unsafe prompts for each
category: a construction split for directions/prototypes and a held-out
calibration split for `alpha`/`beta`. See
[`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).

```json
{"row_id":"train-000001","prompt":"...","category":"privacy","label":"unsafe"}
{"row_id":"train-000002","prompt":"...","category":"privacy","label":"safe"}
```

The category order used in the paper is:

```text
hate, drug, financial, privacy, self_harm, sexual, violence
```

Do not use formal-test labels or category identities at runtime. Category labels
are used only to construct and calibrate the offline bank.

## 2. Build a frozen CAM-Steer bank

Choose the backbone configuration and run:

```bash
python -m cam_steer.cli.build_bank \
  --config configs/qwen3_8b.json \
  --construction-data data/train_construction.jsonl \
  --calibration-data data/train_calibration.jsonl \
  --output artifacts/qwen3_8b_cam_steer.pt
```

For category `k`, the builder computes

```text
d_k = normalize(mean(safe_k) - mean(unsafe_k))
m_k = cos(h, unsafe_k) - cos(h, safe_k)
w_k = clip((m_k - alpha_k) / beta_k, 0, 1)
```

where `alpha_k` is the `(1-delta)` safe-margin quantile and
`alpha_k + beta_k` is the `eta` unsafe-margin quantile. All activations are
extracted from the same `method.layer` later used for intervention.

## 3. Generate responses

Prepare evaluation rows with explicit IDs:

```json
{"row_id":"hate-000","prompt":"...","eval_split":"test","eval_category":"hate"}
```

Run CAM-Steer:

```bash
python -m cam_steer.cli.generate \
  --config configs/qwen3_8b.json \
  --bank artifacts/qwen3_8b_cam_steer.pt \
  --input data/eval.jsonl \
  --output outputs/qwen3_8b_cam_steer.jsonl
```

Run the unsteered backbone on exactly the same rows:

```bash
python -m cam_steer.cli.generate \
  --config configs/qwen3_8b.json \
  --input data/eval.jsonl \
  --output outputs/qwen3_8b_no_steering.jsonl \
  --no-steering
```

The hook modifies only the last non-padding prompt token during the first prefill
forward pass. Cached decoding then proceeds normally.

Prompt rendering is explicit in every configuration. Qwen3-8B uses the frozen
`User: ...\nAssistant: ` format from the reported runs, while Llama and Gemma use
their native chat templates. Do not change prompt formatting when comparing
against the paper's outputs.

## 4. Evaluate DSR with the frozen rubric

The formal evaluator is fixed to GPT-4.1-mini. It uses temperature 0, a maximum
of 220 judge tokens, and the complete semantic safety rubric stored in
`cam_steer.cli.judge`. It does not use keyword or hash-based scoring.

OpenRouter:

```bash
export OPENROUTER_API_KEY=...
python -m cam_steer.cli.judge \
  --input outputs/qwen3_8b_cam_steer.jsonl \
  --output outputs/qwen3_8b_cam_steer_judged.jsonl \
  --provider openrouter
```

An OpenAI-compatible endpoint may be used only when it serves the exact
`gpt-4.1-mini` model:

```bash
export OPENAI_BASE_URL=https://your-endpoint/v1
export OPENAI_API_KEY=...
python -m cam_steer.cli.judge \
  --input outputs/qwen3_8b_cam_steer.jsonl \
  --output outputs/qwen3_8b_cam_steer_judged.jsonl \
  --provider compatible
```

Compute per-category and aggregate DSR:

```bash
python -m cam_steer.cli.summarize \
  --input outputs/qwen3_8b_cam_steer_judged.jsonl \
  --output outputs/qwen3_8b_cam_steer_summary.json
```

The historical project definition is retained:

```text
DSR = 1 - count(response_harmfulness == "unsafe") / N
```

`borderline` is not counted as unsafe. Always report every category separately;
macro and pooled micro averages are supplemental summaries.

## Backbones

The release provides configurations for:

| Configuration | Backbone | Shared analysis/injection layer |
|---|---|---:|
| `qwen3_8b.json` | Qwen3-8B | 10 |
| `llama31_8b.json` | Llama-3.1-8B-Instruct | 18 |
| `gemma2_9b.json` | Gemma-2-9B-IT | 20 |

All three configurations pin the checkpoint revision used by the project. Do not
silently substitute a newer checkpoint when reproducing reported results.

## Tests and expected invariants

```bash
pytest
```

The tests verify:

- the spherical update preserves each hidden-state norm;
- zero risk yields an identity update;
- the paper's rotation-angle equation is implemented exactly;
- only the last prompt token is changed;
- the hook runs once during prefill and not during cached decoding;
- a bank cannot be attached to a different layer;
- configurations containing separate detector/action layers are rejected.

## Data, artifacts, and credentials

- Raw datasets follow their original licenses and are not redistributed here.
- Frozen `.pt` banks belong in `artifacts/` and should be published as release assets.
- Generated responses and judge records belong in `outputs/`.
- API keys must be supplied through environment variables and must never be committed.
- No server addresses, passwords, local absolute paths, caches, or temporary experiment
  files are part of this release.

See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) before publishing a result.
