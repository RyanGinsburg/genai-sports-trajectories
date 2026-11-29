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
- [ ] src/trackB: folds (same-provider val), window cache in runs/ (gitignored), tokenizers, masking, masked baselines; tests
- [ ] Window counts per match and provider (train stride 1 s, val/test 7 s); check sums against 17,550 / 339 / 815 and 10,249 / 339 / 413
- [ ] Grid / displacement clip rates; oracle quantization floors (G0.5, G1, G2, G4, D) per match
- [ ] Baseline ADE/FDE per fold and provider at 5 Hz (r0 + masked conditions)
- [ ] Consistency with the Step 0 numbers on J03WMX
- [ ] Re-check every number against script output
- [ ] STOP

## Gate B2: models and timing
- [ ] Worktree .venv with pinned torch; MPS check
- [ ] src/trackB models; tests: shapes, parity ≤ 5%, tiny overfit per branch
- [ ] Timing on MPS; hours for P1 (140 trainings); decide P2 / P3 with the user
- [ ] Re-check every number against script output
- [ ] STOP

## Gate B3: full runs (after "go")
## Gate B4: analysis
