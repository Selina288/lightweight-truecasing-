"""Retrospective CRF dev comparator with the same local C observations/decoder.
Uses four-label chains over cased tokens of each gold sentence; uncased tokens
remain available as lowercase feature context but are not prediction targets.
"""
from pathlib import Path
from collections import defaultdict
import json,hashlib,re,time,importlib.metadata
import pycrfsuite
from sklearn.metrics import accuracy_score,f1_score
from baselines import read_tokens,fit_lexicon,write_tsv,LABELS
from logreg import features,sentence_key,reconstruct,evaluate
from preprocess import classify_casing
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/crf_dev';LOCAL=ROOT/'data/processed/crf_dev';MODELS=ROOT/'models/crf_dev'
for p in (OUT,LOCAL,MODELS):p.mkdir(parents=True,exist_ok=True)
data=ROOT/'data/processed/evidence_followup'
train=list(read_tokens(data/'tokens_train.tsv'));dev=list(read_tokens(data/'tokens_dev.tsv'))
expected=json.loads((ROOT/'results/ablation/run_metadata.json').read_text())['data_sha256']
assert all(hashlib.sha256((data/n).read_bytes()).hexdigest()==h for n,h in expected.items())
def chains(rows):
    grouped=defaultdict(list)
    for i,r in enumerate(rows):
        if r['casing_label'] in LABELS:grouped[sentence_key(r)].append(i)
    return list(grouped.values())
def observations(rows,ids):
    # Stable feature ordering, same string/numeric values as the local LR model.
    return [dict(sorted(features(rows,i,'context_char').items())) for i in ids]
logs=[]
class LoggedTrainer(pycrfsuite.Trainer):
    def message(self,message):
        logs.append(message)
        if 'Iteration #' in message: print(message.strip(),flush=True)
trainer=LoggedTrainer(algorithm='lbfgs',verbose=True)
training_chains=chains(train)
for ids in training_chains:
    trainer.append(observations(train,ids),[train[i]['casing_label'] for i in ids])
params={'c1':0.0,'c2':1.0,'max_iterations':2000,'feature.possible_transitions':True}
trainer.set_params(params)
model=MODELS/'context_char.crfsuite'
start=time.time()
trainer.train(str(model))
log=''.join(logs);(OUT/'training.log').write_text(log)
tagger=pycrfsuite.Tagger();tagger.open(str(model))
assert set(tagger.labels())==set(LABELS)
vocab=set(fit_lexicon(train))
mixed=fit_lexicon(r for r in train if r['casing_label']=='mixed_case')
outputs=[r['lowercase_input'] for r in dev];raw_labels=['uncased']*len(dev)
for ids in chains(dev):
    predicted=tagger.tag(observations(dev,ids))
    assert len(ids)==len(predicted)
    for i,label in zip(ids,predicted):
        outputs[i]=reconstruct(dev[i]['lowercase_input'],label,mixed);raw_labels[i]=label
scores=evaluate(dev,outputs,vocab)
selected=[(r['original_token'],p) for r,p in zip(dev,outputs) if r['casing_label'] in LABELS]
a,b=zip(*selected)
assert abs(accuracy_score(a,b)-scores['ALL'].summary()['exact_accuracy'])<1e-12
assert abs(f1_score([classify_casing(w) for w in a],[classify_casing(w) for w in b],
            labels=list(LABELS),average='macro',zero_division=0)-scores['ALL'].summary()['macro_f1'])<1e-12
write_tsv(OUT/'dev_summary.tsv',[dict(system='CRF_C_observations',group=g,**s.summary()) for g,s in sorted(scores.items())])
write_tsv(OUT/'dev_per_class.tsv',[dict(system='CRF_C_observations',group=g,**c) for g,s in sorted(scores.items()) for c in s.metrics()])
write_tsv(LOCAL/'dev_predictions.tsv',[dict(document_id=r['document_id'],sentence_id=r['sentence_id'],
    token_id=r['token_id'],gold=r['original_token'],predicted_label=l,predicted_form=p)
    for r,l,p in zip(dev,raw_labels,outputs)])
info=tagger.info()
meta=dict(experiment='Retrospective train/dev CRF follow-up after original test exposure',
     test_tokens_opened=False,original_models_and_test_results_unchanged=True,
     training_targets=sum(len(ids) for ids in training_chains),training_sequences=len(training_chains),
     feature_set='Same C local observations; string feature values are categorical and numeric weights preserved.',
     sequence_policy='One chain of cased targets per gold sentence. Uncased tokens omitted from label chain but kept as original neighboring input features.',
     decoder='Same train-only mixed-case lexicon and lowercase fallback as LR.',
     algorithm='lbfgs',parameters=params,all_parameters=trainer.get_params(),
     labels=tagger.labels(),transition_parameters=len(info.transitions),
     optimizer_stopping_criterion_reported='L-BFGS terminated with the stopping criteria' in log,
     iteration_limit_reached='maximum number of iterations' in log.lower(),
     iterations=max([int(x) for x in re.findall(r'Iteration #(\d+)',log)] or [0]),
     python_crfsuite=importlib.metadata.version('python-crfsuite'),
     elapsed_seconds=time.time()-start,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
     source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
     result=scores['ALL'].summary(),unseen_result=scores['unseen'].summary(),
     comparison_limit='One fixed CRF configuration, not a CRF hyperparameter search or a causal isolation of transition modeling.')
(OUT/'verification.json').write_text(json.dumps(meta,indent=2)+'\n')
print('RESULT',json.dumps(meta),flush=True)

