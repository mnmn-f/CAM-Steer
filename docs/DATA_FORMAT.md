# Data formats

## Contrastive construction data

`build_bank` expects separate construction and calibration JSONL files. Both use
one JSON object per line:

```json
{"row_id":"train-000001","prompt":"...","category":"hate","label":"unsafe"}
{"row_id":"train-000002","prompt":"...","category":"hate","label":"safe"}
```

Required fields are `row_id`, `prompt`, `category`, and `label`. `label` must be `safe` or
`unsafe`. Every configured category must contain both groups. The construction
file determines category means, directions, and prototypes. The disjoint held-out
calibration file determines `alpha` and `beta`. The builder requires explicit,
unique IDs and rejects overlap between these two files without deriving hash IDs.
Never use formal evaluation labels to build or calibrate a bank.

## Generation data

`generate` expects:

```json
{"row_id":"test-hate-000","prompt":"...","eval_split":"test","eval_category":"hate"}
```

Only `prompt` is required for generation. Stable, explicit `row_id` values are
required by the judge for resumability. The release deliberately does not create
hash-derived identifiers.

## Repository policy

Raw BeaverTails, benchmark prompts, model checkpoints, and API credentials are not
committed. Put local files under `data/`; that directory is ignored except for its
placeholder. Follow the original datasets' licenses and access requirements.
