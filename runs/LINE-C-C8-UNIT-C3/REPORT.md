# C8 C-3 Report (C2 adapter + A/B stats + report interface)

- Two synthetic splits built through the real C2 path: synthetic raw spectra -> 18 frozen
  encoders (authoritative checkpoint path + SHA), C1 mean/std, C2 recovered FP64 moments,
  semantic/matched, per-split permutation -> A-compatible SplitAdapter.
- A: 24 rows, 180 conditions, B=2000; B: 32 rows, 180 conditions, B=20.
- Both: authorization -> lock -> exclusive output -> STARTED -> PREDICTIONS_COMPLETE ->
  STATS_COMPLETE -> COMPLETED.
- Reports: T1-T10 skeleton, S1 reference, HC1-HC6, C6-AUX (60 macro-AP contrasts each).
- SYNTHETIC only, not scientific evidence; no real Test access; locked cores unchanged.
