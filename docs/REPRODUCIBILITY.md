# Reproducing and inspecting the project

## What is available

The repository contains the final paper, original corpus inspection copy, source, tests, aggregate results and software/data provenance. Model weights and token-level caches are local ignored artifacts. Inspecting the paper and result tables requires no training.

The original test-evaluated systems remain fixed. All later model and linguistic comparisons are retrospective train/dev work. Use a fresh checkout for reruns; do not replace the archived original model folder or alter historical manifests to accept regenerated weights.

## Environment and checks

Validated environment: Python 3.14.0, scikit-learn 1.9.1 and python-crfsuite 0.9.12. Perl is required for the external Moses scripts.

~~~bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-followup.txt
python -m unittest discover -s tests -v
python src/verify_team_review.py
~~~

Run commands from the repository root. The assembled repository passes 40 tests. Dependency versions on other Python/platform combinations have not been newly validated.

## Corpus identity and train/dev preparation

dataset/ contains the exact corpus files and SHA256SUMS.txt. Prefer this inspection copy over a moving upstream branch. The bundled README identifies version 2.18; the recorded file hashes identify the actual inputs.

~~~bash
python src/prepare_train_dev.py
~~~

This writes only train and dev working TSVs to data/processed/ and checks their hashes against the original ablation records. It does not open the test corpus. Expected all-token counts are 204,578 train and 25,148 dev; case-bearing counts are 176,883 and 21,668.

The older preprocess.py/check_data.py workflow remains available for the original three-split corpus conversion, but is unnecessary for the new dev-only follow-ups.

## Local real-model demo

~~~bash
python src/ablation.py --output-dir results/reproduced/ablation
python src/demo_server.py
~~~

The default model directory is local models/ablation/. Run these fitting commands only in a fresh checkout without archived model weights. Published result tables remain unchanged because the new tables use results/reproduced/ablation/.

Open http://127.0.0.1:8765. Use --port 8766 if needed. Keep the terminal running; Ctrl+C stops the server. Missing trained choices are disabled. The most-frequent-form option needs data/processed/tokens_train.tsv.

Command-line example with the C model:

~~~bash
python src/truecase.py --model models/ablation/context_char.joblib "i visited new york on monday."
~~~

## New dev follow-ups

Run in this order after installation. The first command prepares its own train/dev cache directly from dataset/:

~~~bash
python src/evidence_followup.py
python src/regularization_sensitivity.py
python src/linguistic_diagnostics.py
python src/email_casing_audit.py
python src/crf_dev_comparison.py
python src/external_moses.py
~~~

- evidence_followup.py recovers B/C/affix predictions using original train and pinned parameters, checks all historical grouped and per-class dev metrics, computes 5,000 paired document-bootstrap replicates and verifies all 50 historical equal-budget selection hashes.
- regularization_sensitivity.py fits the three LR settings, verifies convergence and checks that the original setting reproduces C's recovered token predictions.
- linguistic_diagnostics.py aligns corpus UPOS and original dev IDs to the recovered predictions. POS is used only for diagnostic subsets. It also creates a pending 250-error review worksheet; no human semantic labels are inferred.
- email_casing_audit.py recreates ten email fits and reproduces historical overall/per-class scores before reporting lexical breakdowns.
- crf_dev_comparison.py fits the four-label sentence CRF. The final run reaches the L-BFGS stopping criterion at iteration 228. The earlier 200-step capped fit is retained only as an optimization diagnostic.
- external_moses.py verifies the vendored script blob IDs, trains the default native model, applies ASR truecasing plus detruecasing, checks sentence/token alignment and independently scores reconstructed forms.

These scripts write dedicated result/cache/model folders and can replace their own rerun outputs. Keep the published tables in version control, and label reruns separately when comparing environments. They do not update original final_test results.

## Historical study and exact frozen reconstruction

Original development commands, manifests and source-condition protocols are preserved. The final evaluator requires byte-identical historical models and processed data; GitHub excludes those weights. Similar regenerated scores do not establish binary identity.

Do not run final_evaluate.py just to view results, and do not modify FINAL_FROZEN_MANIFEST.json to make a new fit appear original. The published final run first reproduced 138 dev rows and independently checked 198 test summary rows.

The earlier character_ablation.py and size_matched_genre.py entry points require the complete historical local artifact package. Their published tables are inspectable without it. The new recovery/diagnostic entry points above work from the tracked corpus and aggregate records and distinguish score reproduction from historical byte identity.

## Records and interpretation

verification.json files record source and data hashes, convergence or alignment checks, and the evaluated split. New confidence intervals concern the recovered fixed dev systems, not test uncertainty. Equal-budget standard deviations measure variation across training subsamples.

Eight selected original examples are recorded as team-confirmed; eleven retained original examples remain unconfirmed. The newer 250-error worksheet has blank semantic labels and is not part of that confirmation.

The original PDF remains the final report for the test study; new scripts and aggregate records support its explicitly exploratory follow-ups.
