"""Retrospective dev-only uncertainty and equal-budget source diagnostics.
Run from project root with the pinned requirements: python src/evidence_followup.py
No test file is opened; no historical result or model is overwritten.
"""
import csv
import hashlib
import json
import platform
from pathlib import Path
from collections import Counter
from statistics import mean, stdev
import warnings

import numpy as np
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, accuracy_score
from ablation import PARAMETERS
from baselines import LABELS, fit_lexicon, write_tsv
from logreg import features, predict_rows, solver_matrix, evaluate
from character_ablation import family_features, predict_variant
from preprocess import iter_conllu_tokens, write_token_file, classify_casing
from size_matched_genre import sample_indices, SEEDS, CONDITIONS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/evidence_followup'
OUT.mkdir(parents=True, exist_ok=True)
LOCAL = ROOT/'data/processed/evidence_followup'
LOCAL.mkdir(parents=True, exist_ok=True)
def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def load_split(split):
    path = ROOT/'dataset'/f'en_ewt-ud-{split}.conllu'
    rows = [r.as_row() for r in iter_conllu_tokens(path, split)]
    processed = LOCAL/f'tokens_{split}.tsv'
    write_token_file(iter_conllu_tokens(path, split), processed)
    expected = json.loads((ROOT/'results/ablation/run_metadata.json').read_text())['data_sha256'][processed.name]
    assert digest(processed) == expected, 'Historical processed-data hash mismatch'
    return rows
train, dev = load_split('train'), load_split('dev')
assert len(train)==204578 and len(dev)==25148
assert not ({r['document_id'] for r in train} & {r['document_id'] for r in dev})
indices = [i for i,r in enumerate(train) if r['casing_label'] in LABELS]
vocabulary = set(fit_lexicon(train))
mixed = fit_lexicon(r for r in train if r['casing_label']=='mixed_case')
preds, verification = {}, []
refs = read(ROOT/'results/character_ablation/dev_comparison.tsv')
class_refs = read(ROOT/'results/character_ablation/dev_per_class.tsv')
for system in ('context', 'context_char', 'context_affixes'):
    cache = LOCAL/f'{system}_dev_predictions.tsv'
    if cache.exists():
        cached = read(cache)
        assert all((p['document_id'],p['sentence_id'],p['token_id'],p['gold']) ==
                   (r['document_id'],r['sentence_id'],r['token_id'],r['original_token'])
                   for p,r in zip(cached,dev)) and len(cached)==len(dev)
        outputs = [p['predicted_form'] for p in cached]
    else:
        print('Recreating train-only model:', system, flush=True)
        vectorizer = DictVectorizer(dtype=float)
        getter = family_features if system=='context_affixes' else features
        matrix = solver_matrix(vectorizer.fit_transform(getter(train,i,system) for i in indices))
        classifier = LogisticRegression(**PARAMETERS)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            classifier.fit(matrix,[train[i]['casing_label'] for i in indices])
        assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
        bundle = dict(vectorizer=vectorizer,classifier=classifier,mixed_lexicon=mixed,
                      vocabulary=vocabulary,feature_set=system,variant=system)
        outputs = predict_variant(bundle,dev) if system=='context_affixes' else predict_rows(bundle,dev)[0]
        write_tsv(cache,[dict(document_id=r['document_id'],sentence_id=r['sentence_id'],
              token_id=r['token_id'],gold=r['original_token'],predicted_form=p) for r,p in zip(dev,outputs)])
        del matrix, classifier, vectorizer, bundle
    grouped = evaluate(dev,outputs,vocabulary)
    # Verify every recorded group, not just rounded overall accuracy.
    for group,score in grouped.items():
        old = next(r for r in refs if r['system']==system and r['group']==group)
        for metric in ('macro_f1','exact_accuracy','capitalization_required_accuracy'):
            assert abs(score.summary()[metric]-float(old[metric]))<1e-12, (system,group,metric,score.summary()[metric],old[metric])
        for entry in score.metrics():
            old_class = next(r for r in class_refs if r['system']==system and r['group']==group and r['label']==entry['label'])
            for metric in ('support','precision','recall','f1'):
                assert abs(entry[metric]-float(old_class[metric]))<1e-12
    selected = [(r['original_token'],p) for r,p in zip(dev,outputs) if r['casing_label'] in LABELS]
    gold,pred = zip(*selected)
    assert abs(f1_score([classify_casing(w) for w in gold],[classify_casing(w) for w in pred],
                 labels=list(LABELS),average='macro',zero_division=0)-grouped['ALL'].summary()['macro_f1'])<1e-12
    assert abs(accuracy_score(gold,pred)-grouped['ALL'].summary()['exact_accuracy'])<1e-12
    preds[system]=outputs
    verification.append(dict(system=system,all_historical_group_scores_match=True,
                             **grouped['ALL'].summary(),predictions_sha256=digest(cache)))
    print('Historical dev scores verified:',verification[-1],flush=True)

repairs = sum(b!=r['original_token'] and c==r['original_token'] for r,b,c in zip(dev,preds['context'],preds['context_char']))
regressions = sum(b==r['original_token'] and c!=r['original_token'] for r,b,c in zip(dev,preds['context'],preds['context_char']))
assert (repairs,regressions)==(360,180), 'Historical paired error counts differ'

# Per-document sufficient statistics give identical pooled token metrics without
# assuming that tokens from the same document are independent.
docs = sorted({r['document_id'] for r in dev})
doc_index = {d:i for i,d in enumerate(docs)}
doc_genre = {r['document_id']:r['genre'] for r in dev}
strata = [np.array([doc_index[d] for d in docs if doc_genre[d]==g]) for g in sorted(set(doc_genre.values()))]
stats = {}
for system,outputs in preds.items():
    # Columns: flattened 4x4 confusion matrix, exact matches, target count.
    s = np.zeros((len(docs),18),dtype=np.int64)
    for r,p in zip(dev,outputs):
        if r['casing_label'] not in LABELS:
            continue
        d = doc_index[r['document_id']]
        s[d,4*LABELS.index(r['casing_label'])+LABELS.index(classify_casing(p))] += 1
        s[d,16] += int(r['original_token']==p)
        s[d,17] += 1
    stats[system]=s
def metrics(s):
    cm=s[:16].reshape(4,4)
    den=cm.sum(0)+cm.sum(1)
    f=np.divide(2*np.diag(cm),den,out=np.zeros(4,dtype=float),where=den!=0).mean()
    return np.array([f,s[16]/s[17]])
for system,s in stats.items():
    expected=next(r for r in verification if r['system']==system)
    assert np.max(np.abs(metrics(s.sum(0))-[expected['macro_f1'],expected['exact_accuracy']]))<1e-12
rng=np.random.default_rng(20261205)
replicates=5000
draws={s:np.empty((replicates,2)) for s in stats}
for b in range(replicates):
    sampled=np.concatenate([rng.choice(ids,len(ids),replace=True) for ids in strata])
    counts=np.bincount(sampled,minlength=len(docs))
    for system,s in stats.items():
        draws[system][b]=metrics(counts@s)
intervals=[]
for reference in ('context','context_affixes'):
    differences=draws['context_char']-draws[reference]
    point=metrics(stats['context_char'].sum(0))-metrics(stats[reference].sum(0))
    for j,metric in enumerate(('macro_f1','exact_accuracy')):
        low,high=np.quantile(differences[:,j],[.025,.975])
        intervals.append(dict(comparison='context_char_minus_'+reference,metric=metric,
                         difference=float(point[j]),ci_low=float(low),ci_high=float(high),
                         replicates=replicates,documents=len(docs)))
# Identity and resampling invariants.
assert np.array_equal(draws['context_char']-draws['context_char'],np.zeros((replicates,2)))
assert sum(len(ids) for ids in strata)==318
write_tsv(OUT/'dev_paired_bootstrap.tsv',intervals)
print('BOOTSTRAP:',json.dumps(intervals),flush=True)

# Source diagnostics reuse exactly the historical 50 anchor selections and
# historical per-class scores, avoiding further fitting or option searches.
meta=json.loads((ROOT/'results/size_matched_genre/run_metadata.json').read_text())
classes=read(ROOT/'results/size_matched_genre/dev_per_class.tsv')
diag=[]
for run in meta['runs']:
    target,condition,seed=run['target_genre'],run['condition'],run['sampling_seed']
    selected=sample_indices(train,target,condition,20000,seed)
    assert hashlib.sha256((json.dumps(selected)+'\n').encode()).hexdigest()==run['selection_sha256']
    counts=Counter(train[i]['casing_label'] for i in selected)
    assert dict(counts)==run['training_label_counts']
    vocab=set(fit_lexicon(train[i] for i in selected))
    assert len(vocab)==run['vocabulary_size']
    targets=[r for r in dev if r['genre']==target and r['casing_label'] in LABELS]
    gold_counts=Counter(r['casing_label'] for r in targets)
    oov=sum(r['lowercase_input'] not in vocab for r in targets)/len(targets)
    tv=.5*sum(abs(counts[label]/20000-gold_counts[label]/len(targets)) for label in LABELS)
    row=dict(target_genre=target,condition=condition,sampling_seed=seed,
             dev_cased_tokens=len(targets),anchor_vocabulary_size=len(vocab),
             dev_unseen_rate=oov,label_total_variation=tv)
    for label in LABELS:
        row['train_share_'+label]=counts[label]/20000
        row['dev_share_'+label]=gold_counts[label]/len(targets)
        c=next(r for r in classes if r['target_genre']==target and r['condition']==condition and int(r['sampling_seed'])==seed and r['label']==label)
        assert int(c['support'])==gold_counts[label]
        row['dev_f1_'+label]=float(c['f1'])
    diag.append(row)
write_tsv(OUT/'genre_diagnostics_runs.tsv',diag)
aggregate=[]
for target in sorted({r['target_genre'] for r in diag}):
    for condition in CONDITIONS:
        subset=[r for r in diag if r['target_genre']==target and r['condition']==condition]
        row=dict(target_genre=target,condition=condition,repeats=len(subset))
        for key in subset[0]:
            if key not in ('target_genre','condition','sampling_seed'):
                row[key+'_mean']=mean(r[key] for r in subset)
                row[key+'_sd']=stdev(r[key] for r in subset)
        aggregate.append(row)
write_tsv(OUT/'genre_diagnostics_summary.tsv',aggregate)
metadata=dict(repository_commit='a3e126c4d6942c29c61cfa7918257e525bf1aed6',
    retrospective=True,test_data_opened=False,new_test_scores=False,
    prediction_recovery='Train-only refits with pinned historical environment; all historical grouped dev metrics verified to 1e-12. Original binary-model identity cannot be checked.',
    bootstrap=dict(unit='document',strata='genre',paired=True,replicates=5000,seed=20261205,method='percentile 95% CI',conditioning='Fixed recreated models and observed genre-stratified dev documents; no training uncertainty or new confirmatory test claim.'),
    diagnostic_definition='Unseen: target dev cased tokens whose lowercase form is absent from sampled supervised anchors. Neighbor context exposure is not counted as supervised vocabulary. Label distance: total variation between training-anchor and target-dev four-label proportions.',
    verified_models=verification,selection_hashes_verified=50,
    historical_per_class_scores_match=True,paired_error_counts=dict(repairs=repairs,regressions=regressions),
    python=platform.python_version(),sklearn=sklearn.__version__,
    source_sha256=digest(Path(__file__)))
(OUT/'verification.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('Completed: train/dev only; 50 historical selections and per-class supports verified.',flush=True)

