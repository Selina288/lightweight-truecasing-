# Matched-data Moses comparison

The executed comparator is the Moses support-tools truecaser followed by official detruecasing. It uses the original EWT train data, ASR mode for lowercase dev input, the same 21,668 cased dev targets and the same 1,563-token unseen subset.

| Output | Dev exact accuracy | Dev macro-F1 | Unseen exact accuracy |
| --- | ---: | ---: | ---: |
| ASR natural-case output | 85.88% | 0.4439 | 53.10% |
| ASR plus detruecase | 91.18% | 0.5228 | 58.99% |
| Original C reference | 92.26% | 0.5688 | 69.93% |

The raw output is diagnostic because its convention differs from observed sentence-initial casing. The complete pipeline is the primary external comparator.

A fresh December 6 verification reproduces the paper's reported pipeline scores. Upstream scripts are unmodified and pinned under third_party/moses/. The adapter escapes literal XML/factor characters reversibly, sets deterministic Perl hash behavior, and checks token alignment.

Source and aggregate records are included; token-level outputs and the trained native model remain local. This is a retrospective dev comparison, not a new test evaluation, pretrained neural benchmark, or full statistical Moses recaser.
