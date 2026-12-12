# C8 C-4-R2 P0 fix report

- P0: build_test_adapter now slices spectra by authoritative global rows BEFORE the
  adapter; alignment test with rows [4,7] shows spectra [4,7] and labels [4,7].
- test split read directly from multimodal_complete_split.npz (sha verified);
  common.load_split still rejects test.
- generic adapter accepts explicit authorized split label; no object.__setattr__ masking.
- encoders loaded via C.verify_checkpoint + C.load_frozen_model (no path fallback).
- device policy: permuted_infer checked before trained (144 cuda / 6 cpu / 30 frozen).
- thresholds parsed per condition and saved with source sha; scaffold + B=2000 draw saved.
- synthetic-check: {'n_main': 180, 'n_aux': 36, 'n_gate': 72, 'n_encoders': 18, 'rows': 12}.
- dependency manifest: {'total': 565, 'verified': 536, 'trusted': 20, 'blocked': 3, 'missing': 6}.
- candidate remains CANDIDATE; no FROZEN, no approval, no Test access.
