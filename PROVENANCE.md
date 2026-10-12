# Run provenance

Runs stamp `commit` in results.json. A `-dirty` suffix means the run was made
with uncommitted edits; the mapping below resolves those to the commit that
subsequently contained them.

| commit | runs |
|---|---|
| 093a910 | all `v2_*`, `verify_r8_s0*`, `verify_r32_s1`, `place_*`, `sens_*`, `data*`, `lora_r4_s1/s2`, `lora_r16_s1/s2`, `lora_r32_s1/s2` |
| a83245c | `verify_hl12`, `hl4_r8_s0`, `hlspread_r8_s0/s1/s2` |
| d90ae26 | `verify_lovasz0`, `lovasz05_s0/s1/s2` (stamped `a83245c-dirty`; the only uncommitted changes at the time were `losses.py` and the `--lovasz` wiring, both committed in d90ae26) |

Pre-`093a910` runs (no `val_domains` key in args) were superseded by the `v2_*`
reruns and are not used in the paper.