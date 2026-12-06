"""Retrospective train/dev sensitivity of feature-set C, never a new test selection.
From project root: python src/regularization_sensitivity.py
"""
from pathlib import Path
import csv, json, hashlib, warnings, time, platform
import numpy as np
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from baselines import LABELS, read_tokens, fit_lexicon, write_tsv
from logreg import features, solver_matrix, predict_rows, evaluate
from preprocess import classify_casing
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/regularization_sensitivity'
LOCAL=ROOT/'data/processed/regularization_sensitivity'
for p in (OUT,LOCAL):p.mkdir(parents=True,exist_ok=True)
data=ROOT/'data/processed/evidence_followup'
train=list(read_tokens(data/'tokens_train.tsv'));dev=list(read_tokens(data/'tokens_dev.tsv'))
expected=json.loads((ROOT/'results/ablation/run_metadata.json').read_text())['data_sha256']
assert all(hashlib.sha256((data/n).read_bytes()).hexdigest()==h for n,h in expected.items())
indices=[i for i,r in enumerate(train) if r['casing_label'] in LABELS]
vectorizer=DictVectorizer(dtype=float)
x=solver_matrix(vectorizer.fit_transform(features(train,i,'context_char') for i in indices))
y=[train[i]['casing_label'] for i in indices]
vocab=set(fit_lexicon(train));mixed=fit_lexicon(r for r in train if r['casing_label']=='mixed_case')
results=[];classes=[]
for value in (.1,1.,10.):
    start=time.time()
    params=dict(solver='saga',C=value,max_iter=2000,tol=.001,random_state=42)
    classifier=LogisticRegression(**params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning);classifier.fit(x,y)
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in caught)
    bundle=dict(vectorizer=vectorizer,classifier=classifier,mixed_lexicon=mixed,
                vocabulary=vocab,feature_set='context_char')
    outputs,_=predict_rows(bundle,dev)
    scores=evaluate(dev,outputs,vocab)
    selected=[(r['original_token'],p) for r,p in zip(dev,outputs) if r['casing_label'] in LABELS]
    a,b=zip(*selected)
    assert abs(accuracy_score(a,b)-scores['ALL'].summary()['exact_accuracy'])<1e-12
    assert abs(f1_score([classify_casing(w) for w in a],[classify_casing(w) for w in b],
           labels=list(LABELS),average='macro',zero_division=0)-scores['ALL'].summary()['macro_f1'])<1e-12
    if value==1:
        ref=next(r for r in read_tokens(ROOT/'results/ablation/dev_comparison.tsv')
                 if r['system']=='context_char' and r['group']=='ALL')
        assert all(abs(scores['ALL'].summary()[k]-float(ref[k]))<1e-12 for k in ('macro_f1','exact_accuracy'))
        historical=list(read_tokens(data/'context_char_dev_predictions.tsv'))
        assert all(p==r['predicted_form'] for p,r in zip(outputs,historical))
    row=dict(regularization_C=value,converged=converged,iterations=int(classifier.n_iter_.max()),
             **scores['ALL'].summary(),unseen_exact_accuracy=scores['unseen'].summary()['exact_accuracy'],
             seconds=time.time()-start)
    results.append(row)
    classes.extend(dict(regularization_C=value,**c) for c in scores['ALL'].metrics())
    write_tsv(LOCAL/f'C_{value:g}_dev_predictions.tsv',
        [dict(document_id=r['document_id'],sentence_id=r['sentence_id'],token_id=r['token_id'],
              gold=r['original_token'],predicted_form=p) for r,p in zip(dev,outputs)])
    print(row,flush=True)
write_tsv(OUT/'dev_summary.tsv',results);write_tsv(OUT/'dev_per_class.tsv',classes)
meta=dict(design='Retrospective sensitivity check after original test exposure; no new confirmatory selection.',
          feature_set='C/context_char',regularization_grid=[.1,1.,10.],solver_seed=42,
          common_max_iter=2000,tol=.001,original_C1_predictions_reproduced=True,
          test_tokens_opened=False,original_test_results_and_model_unchanged=True,
          vectorizer_fit='original train only',all_converged=all(r['converged'] for r in results),
          python=platform.python_version(),sklearn=sklearn.__version__,
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(OUT/'verification.json').write_text(json.dumps(meta,indent=2)+'\n')

