"""Matched-data Moses truecase/detruecase reproduction on original train/dev.
Run from repository root: python src/external_moses.py
Unmodified vendored Perl scripts; no test tokens, option search or pretrained model.
"""
from pathlib import Path
from collections import defaultdict
import subprocess,os,hashlib,json,html
from sklearn.metrics import accuracy_score,f1_score
from baselines import fit_lexicon,write_tsv,LABELS
from preprocess import iter_conllu_tokens,classify_casing
from logreg import sentence_key,evaluate
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/external_moses'
LOCAL=ROOT/'data/processed/external_moses'
MODEL=ROOT/'models/external_moses'
VENDOR=ROOT/'third_party/moses'
PINS={'train-truecaser.perl':'94ddbf2fa7d1002384a5d93906adbd8672046547',
      'truecase.perl':'cdff621ae9e1da47d6919cba9736b1a30d18d61f',
      'detruecase.perl':'66ca24fa2270c7b972054bdf9c3e317e591ea747'}
def escape(word):
    if any(c.isspace() for c in word):raise ValueError('Whitespace inside a corpus token')
    for a,b in (('&','&amp;'),('|','&#124;'),('<','&lt;'),('>','&gt;'),
                ("'",'&apos;'),('"','&quot;'),('[','&#91;'),(']','&#93;')):
        word=word.replace(a,b)
    return word
def grouped(rows):
    sentences=defaultdict(list)
    for r in rows:sentences[sentence_key(r)].append(r)
    return list(sentences.values())
def decode(text,sentences):
    lines=text.splitlines()
    assert len(lines)==len(sentences),'Sentence count changed'
    forms=[]
    for line,rows in zip(lines,sentences):
        words=line.split()
        assert len(words)==len(rows),'Token count changed'
        forms.extend(html.unescape(w) for w in words)
    return forms
def main():
    for name,expected in PINS.items():
        data=(VENDOR/name).read_bytes()
        actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        assert actual==expected,(name,actual,expected)
    for p in (OUT,LOCAL,MODEL):p.mkdir(parents=True,exist_ok=True)
    train=[r.as_row() for r in iter_conllu_tokens(ROOT/'dataset/en_ewt-ud-train.conllu','train')]
    dev=[r.as_row() for r in iter_conllu_tokens(ROOT/'dataset/en_ewt-ud-dev.conllu','dev')]
    assert len(train)==204578 and len(dev)==25148
    tr=grouped(train);de=grouped(dev)
    training=''.join(' '.join(escape(r['original_token']) for r in rows)+'\n' for rows in tr)
    inputs=''.join(' '.join(escape(r['lowercase_input']) for r in rows)+'\n' for rows in de)
    corpus=LOCAL/'train_escaped.txt';corpus.write_text(training)
    env=dict(os.environ,PERL_HASH_SEED='0',PERL_PERTURB_KEYS='0')
    path=MODEL/'truecase.model'
    subprocess.run(['perl',str(VENDOR/'train-truecaser.perl'),'--model',str(path),'--corpus',str(corpus)],env=env,check=True)
    raw=subprocess.run(['perl',str(VENDOR/'truecase.perl'),'--model',str(path),'--asr'],
        input=inputs,text=True,encoding='utf-8',capture_output=True,env=env,check=True).stdout
    final=subprocess.run(['perl',str(VENDOR/'detruecase.perl')],input=raw,
        text=True,encoding='utf-8',capture_output=True,env=env,check=True).stdout
    outputs={'moses_asr_raw':decode(raw,de),'moses_asr_detruecase':decode(final,de)}
    vocab=fit_lexicon(train);summaries=[];classes=[]
    for name,forms in outputs.items():
        scores=evaluate(dev,forms,vocab)
        for group,s in sorted(scores.items()):
            summaries.append(dict(system=name,split='dev',group=group,**s.summary()))
            classes.extend(dict(system=name,split='dev',group=group,**c) for c in s.metrics())
        selected=[(r['original_token'],p) for r,p in zip(dev,forms) if r['casing_label'] in LABELS]
        a,b=zip(*selected)
        assert abs(accuracy_score(a,b)-scores['ALL'].summary()['exact_accuracy'])<1e-12
        assert abs(f1_score([classify_casing(w) for w in a],[classify_casing(w) for w in b],
                  labels=list(LABELS),average='macro',zero_division=0)-scores['ALL'].summary()['macro_f1'])<1e-12
        write_tsv(LOCAL/(name+'_predictions.tsv'),[dict(document_id=r['document_id'],sentence_id=r['sentence_id'],
            token_id=r['token_id'],gold=r['original_token'],predicted_form=p) for r,p in zip(dev,forms)])
        print(name,scores['ALL'].summary(),'unseen',scores['unseen'].summary(),flush=True)
    write_tsv(OUT/'dev_comparison.tsv',summaries);write_tsv(OUT/'dev_per_class.tsv',classes)
    full=next(r for r in summaries if r['system']=='moses_asr_detruecase' and r['group']=='ALL')
    # Historical paper reports rounded values; this runner must reproduce them.
    assert round(full['macro_f1'],4)==.5228 and round(100*full['exact_accuracy'],2)==91.18,full
    record=dict(status='completed',split='dev',test_tokens_opened=False,retrospective=True,
        verification_date='2026-12-06',historical_paper_scores_reproduced_at_reported_precision=True,
        scripts_git_blobs=PINS,escaping='Reversible XML/markup/factor escaping; html.unescape once after native decoding.',
        perl_environment={'PERL_HASH_SEED':'0','PERL_PERTURB_KEYS':'0'},
        token_alignment_verified=True,independent_metrics_verified=True,
        data_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
           (ROOT/'dataset/en_ewt-ud-train.conllu',ROOT/'dataset/en_ewt-ud-dev.conllu')},
        model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Support-tools truecaser/detruecaser, not the full statistical recaser.',
        evaluation_policy='Pipeline fixed to default training, --asr truecasing, then official detruecasing.')
    (OUT/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
if __name__=='__main__':main()

