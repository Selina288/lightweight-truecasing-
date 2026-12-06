# Current Execution Status — December 6, 2026

- The final paper and self-contained source are in paper/.
- Original train-only models and official test scores remain fixed.
- Later dev-only studies include the character-family, equal-budget, Moses, regularization, CRF, bootstrap and linguistic analyses.
- The public CRF result is from the converged 228-iteration fit; the earlier capped fit is only an optimization diagnostic.
- The regularization grid retains the original setting as its highest macro-F1 configuration.
- Ten recreated email fits reproduce historical overall and per-class scores.
- The assembled project passes 40 tests.
- Eight original selected examples remain team-confirmed; eleven original retained examples remain unconfirmed. The separate 250-error worksheet is pending semantic review.
- Current actual contributions match the final paper in ACTUAL_CONTRIBUTIONS.md.
- New code, aggregate tables and original corpus files are tracked; model weights and prediction caches remain local.

## Historical final-evaluation execution record

The following record describes the original evaluation stage. Later work does not change its test scores or historical manifests.

> Current review status: the user reports team confirmation of eight selected development examples (IDs 1, 5, 2, 8, 12, 14, 15, 19); eleven remain unconfirmed. See TEAM_REVIEW_STATUS.md. Historical pending statements below describe the earlier execution stage. No models, gold labels or experiment scores changed.

# Final Execution Status

The user requested completion of the fixed final evaluation and separately stated that team review of the 19 qualitative examples remains pending. The two statuses are reported separately.

- Fixed code and existing trained-model hashes were captured before final test scoring.
- The unified evaluator reproduced 138 previous dev rows.
- The official test evaluation then completed without model fitting or gold changes.
- Independent metrics verified 198 test summary rows and preserved artifact hashes.
- Twenty-seven tests passed.
- Team qualitative confirmation remains pending. No row was marked confirmed.
- No formal preregistration or human approval is implied by the artifact manifest.

See results/final_test/REPORT.md for final results. The earlier FINAL_EVALUATION_PLAN.md and PRETEST_ARTIFACT_MANIFEST.json are retained as preparation records; FINAL_FROZEN_MANIFEST.json is the artifact inventory actually used by the unified evaluator.
