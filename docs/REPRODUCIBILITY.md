# Reproducibility checklist

1. Record the exact model revision in each configuration before release.
2. Construct directions and prototypes from train/calibration data only.
3. Keep category order fixed across data, configuration, bank, generation, and analysis.
4. Use the single `method.layer` for activation extraction and runtime intervention.
5. Freeze the bank and maximum angles before opening the formal test outputs.
6. Generate greedily with 128 new tokens unless the reported experiment states otherwise.
7. Evaluate every compared method on the same explicit `row_id` set.
8. Use only GPT-4.1-mini with the versioned semantic rubric in `cam_steer.cli.judge`.
9. Report category-level results; do not replace them with only a pooled average.
10. Record failed judge calls and complete them before computing final DSR.

The public package intentionally excludes layer sweeps, decoupled detector/action
layers, cross-layer transport, post-hoc routing branches, and exploratory parameter
searches. Those are not part of the method described in the paper.

