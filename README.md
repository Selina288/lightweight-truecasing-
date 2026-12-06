# A Cross-Genre Evaluation of Lightweight Truecasing for Informal English

Restore observed capitalization from lowercase text, and study when local context, spelling features and training genre help.

**Authors:** Selina Yao, Jessie Zhang and Adrian Berkmans.

- [Final paper (PDF)](paper/truecasing_final_paper.pdf) · [Self-contained LaTeX source](paper/main.tex)
- [Dataset, attribution and checksums](dataset/) · [Actual contributions](docs/ACTUAL_CONTRIBUTIONS.md)
- [Reproduction guide](docs/REPRODUCIBILITY.md) · [中文 Demo guide](DEMO_GUIDE_zh.md)

## Status and scope

The original test evaluation is complete. Later **dev-only** follow-ups include character-family ablations, equal-budget genre comparisons, document-bootstrap intervals, a matched Moses pipeline, a regularization grid, a linear-chain CRF, and linguistic diagnostics. Original test models and scores are unchanged. Follow-ups were designed after the original test outcomes were known; their development scores are not new held-out test results.

The target is the corpus's original casing, including informal inconsistencies. The models predict one casing category per token, then reconstruct its surface form. Character features are model inputs, not character-by-character output generation.

## Data and task

UD English Web Treebank covers answers (Yahoo Answers), email, newsgroup, reviews and weblog. We preserve official train/dev/test partitions and gold token/sentence boundaries.

| Split | Documents | Sentences | All tokens | Scored cased tokens |
| --- | ---: | ---: | ---: | ---: |
| Train | 540 | 12,544 | 204,578 | 176,883 |
| Dev | 318 | 2,001 | 25,148 | 21,668 |
| Test | 316 | 2,077 | 25,094 | 21,430 |

Labels are lowercase, initial uppercase, all uppercase and mixed case. A one-letter capital such as I is initial uppercase. Uncased tokens remain as context but do not enter target scores. Corpus UPOS tags are used only for post-hoc linguistic subsets, never as classifier input features.

## Original official test results

Four-class macro-F1 is the primary score; exact-form accuracy measures full token reconstruction. Scores use the same 21,430 case-bearing test tokens.

| System | Exact accuracy | Macro-F1 | Capitalization-required accuracy |
| --- | ---: | ---: | ---: |
| All lowercase / majority label | 80.25% | 0.2226 | 0.00% |
| Sentence initial | 86.26% | 0.3695 | 37.33% |
| Most frequent training form | 85.73% | 0.4905 | 38.46% |
| A: lexical and position | 89.72% | 0.4990 | 59.15% |
| B: add neighboring tokens | 90.27% | 0.5175 | 63.29% |
| C: add character features | **91.50%** | **0.5823** | **71.65%** |

On the common 1,652-token unseen test subset, C reaches 68.16% exact accuracy versus B's 59.38%. Capitalization-required accuracy uses a different population: the 4,233 gold tokens requiring capitals.

[Full test records](results/final_test/) · [Original development comparison](results/ablation/)

## Models and new development checks

A uses the lowercase word, sentence-initial indicator and length. B adds immediate lowercase neighbors. C adds prefixes/suffixes of lengths 1–4 and normalized binary character 2–4 grams. Learned features and mixed-case dictionaries use train only.

The regularization grid varies the LR estimator's C parameter, distinct from the feature-set name C. The CRF uses the same local C observations and decoder, with four-label chains over cased tokens in each gold sentence.

| Dev configuration | Exact accuracy | Macro-F1 | Unseen exact accuracy |
| --- | ---: | ---: | ---: |
| LR, regularization C = 0.1 | 91.90% | 0.5383 | 68.59% |
| LR, regularization C = 1 | 92.26% | **0.5688** | 69.93% |
| LR, regularization C = 10 | 91.93% | 0.5570 | 70.38% |
| CRF, one fixed configuration | **92.50%** | 0.5602 | **72.55%** |

All reported fits converge. The original LR setting has the highest macro-F1 in this grid. The CRF improves exact and unseen accuracy but not the primary score.

[Regularization records](results/regularization_sensitivity/) · [CRF records](results/crf_dev/) · [Character-family results](results/character_ablation/)

The paired, genre-stratified document bootstrap uses 5,000 dev replicates. The C−B macro-F1 difference is 0.0442, with 95% percentile interval [0.0199, 0.0737]. The C−affix difference is 0.0006, with interval [−0.0029, 0.0037]. These are dev intervals for recovered fixed systems, not test intervals.

[Bootstrap and source-diagnostic records](results/evidence_followup/)

## Linguistic findings

Exact-form error rates below use complete, explicitly defined dev populations. They overlap and must not be summed.

| Population | Tokens | B error rate | C error rate |
| --- | ---: | ---: | ---: |
| First cased token in sentence | 1,979 | 16.02% | 15.66% |
| Noninitial PROPN-tagged tokens | 1,595 | 52.29% | 38.75% |
| Noninitial lowercase NOUN/ADJ | 5,166 | 1.63% | 3.04% |
| Gold all uppercase | 304 | 75.00% | 64.14% |
| Gold mixed case | 66 | 100.00% | 96.97% |

C helps recognize names but also introduces capitals on ordinary words. Of the 220 net fewer PROPN errors, 216 occur away from sentence openings. Mixed-case recovery remains weak with the shared dictionary decoder.

At equal 20,000-token supervised budgets, in-genre training consistently wins for email, newsgroup and weblog; answers favors the other four genres, while reviews shows little separation. Coverage alone does not explain the ranking.

Email provides a concrete breakdown: in-genre models recover an average of 17.4 of 18 AM/PM tokens, versus 5.0 for other-genre models; other uppercase forms improve from 2.6 to 20.2 correct out of 69. Mixed-case email filenames and addresses remain difficult.

[Linguistic counts and email replication](results/linguistic_diagnostics/) · [Equal-budget study](results/size_matched_genre/)

Eight selected contextual examples are team-confirmed. The separate [250-error worksheet](docs/stratified_250_error_review.tsv) is **pending semantic review**; it is not an independently annotated frequency study or 250 confirmed examples.

## Executed external comparison

The unmodified Moses support-tools truecaser/detruecaser is trained on the same EWT train data, applied in ASR mode, then detruecased. On dev it reaches **91.18% exact accuracy, 0.5228 macro-F1 and 58.99% unseen accuracy**, compared with C's 92.26%, 0.5688 and 69.93%.

The adapter preserves token alignment through reversible escaping. The three upstream Perl scripts and LGPL license are included, with Git blob pins. A fresh verification reproduced the paper's reported scores. This is not the full Moses statistical recaser or a ranking against current neural systems.

[Moses results](results/external_moses/) · [Upstream scripts and notices](third_party/moses/)

## Install, test and run the demo

Use a **fresh checkout** with Python 3.14.0, scikit-learn 1.9.1 and python-crfsuite 0.9.12. The checked requirements are in the original requirements.txt plus the follow-up file. Perl is needed only for Moses.

~~~bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-followup.txt
python -m unittest discover -s tests -v
python src/verify_team_review.py
~~~

The assembled project passes **40 tests**, including three Moses adapter/native-pipeline checks. The current qualitative-review command validates recorded confirmation flags, not the fact of human review itself.

To fit local demo models without altering the published result tables:

~~~bash
python src/prepare_train_dev.py
python src/ablation.py --output-dir results/reproduced/ablation
python src/demo_server.py
~~~

Open http://127.0.0.1:8765 while the server is running. Stop with Ctrl+C. Models are loaded locally; missing trained choices are disabled. The UI displays saved dev scores, not accuracy estimates for typed text. Do not open web/index.html directly.

For the new research follow-ups, see [the reproduction guide](docs/REPRODUCIBILITY.md). No rerun of final_evaluate.py is needed to inspect published test results.

## Repository map

| Folder | Contents |
| --- | --- |
| paper/ | Final PDF and complete self-contained LaTeX source |
| dataset/ | Original CoNLL-U files, source attribution, license and SHA-256 sums |
| src/ | Preprocessing, models, scoring, diagnostics and local server |
| results/ | Aggregate scores, experiment reports and verification metadata |
| tests/ | Automated checks |
| web/ | HTML, CSS and JavaScript for the local demo |
| third_party/moses/ | Unmodified external Perl scripts, license and source pins |
| docs/ | Reproduction guide, actual contributions, protocols and review records |

Processed tokens, per-token prediction caches, model weights and virtual environments stay in ignored local directories. Original frozen manifests and historical protocol records are retained; [the current status](docs/FINAL_EXECUTION_STATUS.md) distinguishes them from later work.

Data originate from [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT). Corpus-derived excerpts retain CC BY-SA 4.0 terms; see dataset/LICENSE.txt and docs/CORPUS_EXCERPT_LICENSE.txt.
