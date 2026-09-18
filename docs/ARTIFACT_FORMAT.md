# Frozen bank format

`CAMSteerBank.save()` writes a PyTorch dictionary with:

- `categories`: ordered category names;
- `layer`: the single layer used for extraction, risk estimation, and injection;
- `directions`: normalized safe-minus-unsafe directions, shape `[K, D]`;
- `safe_prototypes` and `unsafe_prototypes`, shape `[K, D]`;
- `alpha` and `beta`: category-wise linear calibration parameters;
- `max_angles`: category-wise maximum angles in radians;
- model identity metadata;
- `same_layer_detection_and_intervention: true`.

Loading rejects banks that omit the same-layer declaration. Runtime configuration
must use the same category order and the same `layer` value as the bank.

