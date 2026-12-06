# Track B task list

## Prereqs
- [x] main contains bfd1cdd, clean; src/common, configs/split.json, docs/COMMON_API.md present
- [x] Test suite: 59 passed, 0 failed (12 files)
- [x] Worktree ../wt-track-b on branch track-b/coords-vs-tokens; data/standardized idsse 7 / metrica 3 / wcsf 1; core.hooksPath = .githooks

## Gate B0: design
- [x] docs/track_b_design.md written
- [x] Re-check numbers against script output (fold order, parameter estimates, 0.383·r, 34,048 joint classes, 17,550/7 ≈ 2,507)
- [x] User approval with changes (2026-11-29); revision 2 written, parity re-checked (A-disp +0.03%, D +0.81%)
- [x] Commit design + task list (docs only, no push)

## Gate B1: data and baselines
- [x] src/trackB: folds (same-provider val), window cache in runs/ (gitignored), tokenizers, masking, masked baselines; tests/test_trackB_b1.py (7 pass)
- [x] Window counts per match and provider (train stride 1 s, val/test 7 s); sums equal 17,550 / 339 / 815 and 10,249 / 339 / 413
- [x] Grid / displacement clip rates; oracle quantization floors (G0.5, G1, G2, G4, D) per match
- [x] Baseline ADE/FDE per fold and provider at 5 Hz (r0 + masked conditions); masked = common at r0 (diff 0)
- [x] Consistency with the Step 0 numbers on J03WMX (Step 0 setup reproduced exactly)
- [x] Re-check every number against script output (results/track_b/b1_*.csv, runs/logs/b1_stdout.txt)
- [x] Flagged: src/common bug (measured_share_by_phase on all-null quality_flag), worked around in src/trackB/data.py
- [x] Flagged: J03WN1 has 20 test / 137 train windows; it is fold 0's val match (LR grid)
- [x] User approval (2026-11-29); B1 code and tables committed (1710e93)
- [x] LR grid moved to fold 1 (val J03WOH); fold 2 pre-registered tuning-adjacent; H1 with/without fold 2; exploratory without fold 1
- [x] src/common fix on common/fix-null-quality-flag (worktree ../wt-common-fix, 0188efc, not merged); workaround kept in data.py
- [x] Speed filter > 15 m/s counted (IDSSE 0, WCSF 0, Metrica 218 train / 31 test) and pre-registered; scope = in-play windows (design rev 3)
- [x] B1 tables regenerated with the speed filter; re-checked against runs/logs/b1_stdout.txt

## Gate B2: models and timing
- [x] Worktree .venv (Python 3.14.8) with torch 2.15.0 pinned in requirements-trackB.txt; MPS available and built
- [x] src/trackB/families.py, model.py, train.py; tests/test_trackB_model.py (shapes, parity, shared backbone, decode of targets, masked inputs hidden): 5 pass
- [x] nn.MultiheadAttention replaced by an equivalent fused-QKV + SDPA module (same parameters; ~3x faster on MPS)
- [x] Precision option "bf16-backbone" (embeddings, trunk, heads stay fp32: bf16 would quantize scaled coordinates to ~0.2 m)
- [ ] Tiny overfit, all 7 families (tests/test_trackB_overfit.py)
- [ ] Timing on MPS; hours for P1 (12 LR-grid + 128 main = 140 trainings); propose reductions; decide P2 / P3 with the user
- [ ] Re-check every number against script output
- [ ] STOP

## Gate B3: full runs (after "go")
## Gate B4: analysis
