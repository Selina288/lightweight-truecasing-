"""Recreate the ten historical equal-budget email fits for lexical diagnostics.
Train/dev only. All selection hashes, overall metrics, and per-class scores must
match the historical experiment before using the new breakdowns.
"""
from pathlib import Path
from collections import Counter
import json,hashlib,warnings,csv
from statistics import mean
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from ablation import PARAMETERS
from baselines import read_tokens,fit_lexicon,write_tsv,LABELS
from logreg import features,solver_matrix,predict_rows,evaluate
from size_matched_genre import sample_indices,CONDITIONS,SEEDS
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/linguistic_diagnostics'
LOCAL=ROOT/'data/processed/linguistic_diagnostics'
data=ROOT/'data/processed/evidence_followup'
train=list(read_tokens(data/'tokens_train.tsv'))
dev=[r for r in read_tokens(data/'tokens_dev.tsv') if r['genre']=='email']
meta=json.loads((ROOT/'results/size_matched_genre/run_metadata.json').read_text())
old_runs=list(read_tokens(ROOT/'results/size_matched_genre/dev_runs.tsv'))
old_classes=list(read_tokens(ROOT/'results/size_matched_genre/dev_per_class.tsv'))
results=[]
for condition in CONDITIONS:
    for seed in SEEDS:
        historical=next(r for r in meta['runs'] if r['target_genre']=='email' and r['condition']==condition and r['sampling_seed']==seed)
        selected=sample_indices(train,'email',condition,20000,seed)
        assert hashlib.sha256((json.dumps(selected)+'\n').encode()).hexdigest()==historical['selection_sha256']
        chosen=[train[i] for i in selected]
        vectorizer=DictVectorizer(dtype=float)
        x=solver_matrix(vectorizer.fit_transform(features(train,i,'context_char') for i in selected))
        classifier=LogisticRegression(**PARAMETERS)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning)
            classifier.fit(x,[r['casing_label'] for r in chosen])
        assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
        bundle=dict(vectorizer=vectorizer,classifier=classifier,feature_set='context_char',
            vocabulary=set(fit_lexicon(chosen)),mixed_lexicon=fit_lexicon(r for r in chosen if r['casing_label']=='mixed_case'))
        outputs,_=predict_rows(bundle,dev)
        score=evaluate(dev,outputs,bundle['vocabulary'])['ALL']
        old=next(r for r in old_runs if r['target_genre']=='email' and r['condition']==condition and int(r['sampling_seed'])==seed)
        assert all(abs(score.summary()[k]-float(old[k]))<1e-12 for k in ('macro_f1','exact_accuracy','capitalization_required_accuracy'))
        for c in score.metrics():
            old_c=next(r for r in old_classes if r['target_genre']=='email' and r['condition']==condition and int(r['sampling_seed'])==seed and r['label']==c['label'])
            assert all(abs(c[k]-float(old_c[k]))<1e-12 for k in ('support','precision','recall','f1'))
        upper=[i for i,r in enumerate(dev) if r['casing_label']=='all_uppercase']
        ampm=[i for i in upper if dev[i]['original_token'] in ('AM','PM')]
        other=[i for i in upper if i not in set(ampm)]
        row=dict(condition=condition,sampling_seed=seed,uppercase_tokens=len(upper),
                 ampm_tokens=len(ampm),other_upper_tokens=len(other),
                 uppercase_correct=sum(outputs[i]==dev[i]['original_token'] for i in upper),
                 ampm_correct=sum(outputs[i]==dev[i]['original_token'] for i in ampm),
                 other_upper_correct=sum(outputs[i]==dev[i]['original_token'] for i in other),
                 uppercase_false_positives=next(c for c in score.metrics() if c['label']=='all_uppercase')['precision'])
        # Above precision retained under its own accurately named field.
        row['uppercase_precision']=row.pop('uppercase_false_positives')
        results.append(row)
        write_tsv(LOCAL/f'email_{condition}_seed{seed}.tsv',
             [dict(document_id=r['document_id'],sentence_id=r['sentence_id'],token_id=r['token_id'],
                   gold=r['original_token'],predicted_form=p) for r,p in zip(dev,outputs)])
        print(row,flush=True)
write_tsv(OUT/'email_uppercase_runs.tsv',results)
summary=[]
for condition in CONDITIONS:
    selected=[r for r in results if r['condition']==condition]
    row=dict(condition=condition,repeats=5)
    for key in selected[0]:
        if key not in ('condition','sampling_seed'):
            row[key+'_mean']=mean(r[key] for r in selected)
    summary.append(row)
write_tsv(OUT/'email_uppercase_summary.tsv',summary)
(OUT/'email_verification.json').write_text(json.dumps(dict(recreated_fits=10,selection_hashes_verified=10,
     historical_overall_and_perclass_scores_reproduced=True,
     test_tokens_opened=False,solver_parameters=PARAMETERS,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
print('SUMMARY',summary,flush=True)

