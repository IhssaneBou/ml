# KArSL Signer-Independent Feature Extraction — Root Cause Analysis

## Diagnosis: Backbone weights were never loaded

The SwinTransformer3D backbone was instantiated but **no pretrained checkpoint was loaded** before feature extraction. The model ran with random (Xavier/Kaiming-initialized) weights.

### Evidence

| Diagnostic | Observation | Expected (pretrained) | Conclusion |
|---|---|---|---|
| Cross-class cosine sim (same signer) | 0.999 | < 0.5 | No class discrimination |
| Same-class cross-signer sim | 0.91 | > 0.8 | Signer variation dominates |
| Between/within ratio | 1.53 | >> 10 | Near-random features |
| Raw input diff | 0.62 | — | Inputs are fine |
| Even 37K-dim unpooled sim | 0.92 | < 0.5 | Problem is in backbone, not pooling |
| Feature mean/std | 0.0 / 0.88 | Non-zero mean, variable std | LayerNorm on random weights centers everything |

### Why random weights produce these symptoms

A randomly initialized transformer applies random projections + LayerNorm at every layer. LayerNorm forces each feature dimension to zero-mean, unit-variance *per sample*, causing all outputs to cluster in a narrow cone regardless of input content. The residual input variation (0.92 cosine similarity even at 37K dims) comes from low-level statistics (brightness, motion magnitude) that differ slightly between videos — but no *semantic* information is extracted.

### Why SD accuracy was 98.11%

The signer-dependent pipeline likely:
1. Loaded Kinetics-400 pretrained weights, OR
2. Trained the backbone end-to-end (not frozen)

Either way, that pipeline had meaningful weights. The SI extraction session created a **new** `SwinTransformer3D()` instance without reloading any checkpoint.

## Fix

Add `backbone.load_state_dict(...)` before extraction. See `extract_si_features.py` for the corrected code.

Two checkpoint options:
1. **Kinetics-400 pretrained weights** — the same starting point, gives general video features
2. **Your SD-trained checkpoint** — better, since the backbone learned sign-specific features during SD training (but may overfit to training signers)

Option 2 is recommended if available, as it produced 98.11% SD accuracy.

## Additional recommendation

Use `float32` instead of `float16` for saved features. Half-precision has only ~3 decimal digits of precision, which can further degrade small but meaningful differences between classes.
