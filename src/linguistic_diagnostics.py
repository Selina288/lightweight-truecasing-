"""Post-hoc linguistic populations on original dev; gold UPOS is diagnostic only.
No POS feature is added to a classifier. No test token is opened.
"""
from pathlib import Path
from collections import defaultdict,Counter
import csv,json,hashlib,random,re
from baselines import read_tokens,write_tsv,LABELS
from preprocess import classify_casing
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/linguistic_diagnostics';OUT.mkdir(parents=True,exist_ok=True)
LOCAL=ROOT/'data/processed/linguistic_diagnostics';LOCAL.mkdir(parents=True,exist_ok=True)
data=ROOT/'data/processed/evidence_followup'
dev=list(read_tokens(data/'tokens_dev.tsv'))
pred={s:list(read_tokens(data/f'{s}_dev_predictions.tsv')) for s in ('context','context_char')}
annotations=[];doc=None;sent=None;paragraph=None;tokens=[]
for line in (ROOT/'dataset/en_ewt-ud-dev.conllu').read_text().splitlines():
    if line.startswith('# newdoc id = '):doc=line.split(' = ',1)[1]
    elif line.startswith('# sent_id = '):sent=line.split(' = ',1)[1]
    elif line.startswith('# newpar id = '):paragraph=line.split(' = ',1)[1]
    elif line and not line.startswith('#'):
        c=line.split('\t')
        if c[0].isdigit():
            annotations.append(dict(document_id=doc,sentence_id=sent,token_id=c[0],form=c[1],
                                    lemma=c[2],upos=c[3],paragraph_id=paragraph))
assert len(dev)==len(annotations)==25148
sentences=defaultdict(list)
for i,(r,a) in enumerate(zip(dev,annotations)):
    assert (r['document_id'],r['sentence_id'],r['token_id'],r['original_token'])==(a['document_id'],a['sentence_id'],a['token_id'],a['form'])
    for system,ps in pred.items():
        assert (ps[i]['document_id'],ps[i]['sentence_id'],ps[i]['token_id'],ps[i]['gold'])==(r['document_id'],r['sentence_id'],r['token_id'],r['original_token'])
    sentences[(r['document_id'],r['sentence_id'])].append(i)
first={ids[0] for ids in sentences.values()}
first_cased={next(i for i in ids if dev[i]['casing_label'] in LABELS) for ids in sentences.values()
             if any(dev[i]['casing_label'] in LABELS for i in ids)}
def flags(i):
    r=dev[i];a=annotations[i];label=r['casing_label']
    if label not in LABELS:return []
    out=['all_cased']
    if i in first_cased:out.append('first_cased_in_sentence')
    if a['upos']=='PROPN':out.append('gold_UPOS_PROPN')
    if a['upos']=='PROPN' and i not in first_cased:out.append('noninitial_PROPN')
    if label=='all_uppercase':out.append('gold_all_uppercase')
    if label=='mixed_case':out.append('gold_mixed_case')
    if i not in first_cased and a['upos'] in ('NOUN','ADJ') and label=='lowercase':
        out.append('noninitial_lower_NOUN_ADJ')
    return out
pop=defaultdict(list)
for i,r in enumerate(dev):
    for flag in flags(i):
        for group in ('ALL',r['genre']):pop[(group,flag)].append(i)
summary=[]
for (group,flag),ids in sorted(pop.items()):
    row=dict(group=group,population=flag,tokens=len(ids))
    for system in pred:
        row[system+'_errors']=sum(pred[system][i]['predicted_form']!=dev[i]['original_token'] for i in ids)
        row[system+'_error_rate']=row[system+'_errors']/len(ids)
    summary.append(row)
write_tsv(OUT/'dev_population_errors.tsv',summary)
# Describe actual forms, keeping errors separate from correct predictions.
words=defaultdict(Counter)
for i,r in enumerate(dev):
    if r['casing_label']=='all_uppercase':
        for system in pred:
            state='correct' if pred[system][i]['predicted_form']==r['original_token'] else 'error'
            words[(r['genre'],system,state)][r['original_token']]+=1
terms=[dict(genre=g,system=s,outcome=o,form=form,tokens=n) for (g,s,o),c in sorted(words.items()) for form,n in c.most_common()]
write_tsv(OUT/'dev_uppercase_form_counts.tsv',terms)
# Reproducible inspection material, not a fabricated human-coded frequency table.
sample=[]
for genre in sorted({r['genre'] for r in dev}):
    candidates=[i for i,r in enumerate(dev) if r['genre']==genre and r['casing_label'] in LABELS
                and pred['context_char'][i]['predicted_form']!=r['original_token']]
    selected=sorted(random.Random('linguistic-audit-20261206-'+genre).sample(candidates,min(50,len(candidates))))
    for i in selected:
        r=dev[i];ids=sentences[(r['document_id'],r['sentence_id'])]
        context=' '.join('['+dev[j]['original_token']+']' if j==i else dev[j]['original_token'] for j in ids)
        sample.append(dict(genre=genre,document_id=r['document_id'],sentence_id=r['sentence_id'],token_id=r['token_id'],
             gold=r['original_token'],B=pred['context'][i]['predicted_form'],C=pred['context_char'][i]['predicted_form'],
             upos=annotations[i]['upos'],first_cased_in_sentence=i in first_cased,
             automatic_populations=';'.join(flags(i)),context=context,
             reviewed_phenomenon='',review_status='pending_contextual_review'))
write_tsv(LOCAL/'stratified_250_error_review.tsv',sample)
# Context records for every uppercase/mixed-case error and every email uppercase target.
contexts=[]
for i,r in enumerate(dev):
    if r['casing_label'] in ('all_uppercase','mixed_case'):
        ids=sentences[(r['document_id'],r['sentence_id'])]
        context=' '.join('['+dev[j]['original_token']+']' if j==i else dev[j]['original_token'] for j in ids)
        contexts.append(dict(genre=r['genre'],gold=r['original_token'],B=pred['context'][i]['predicted_form'],
            C=pred['context_char'][i]['predicted_form'],upos=annotations[i]['upos'],context=context,
            document_id=r['document_id'],sentence_id=r['sentence_id'],token_id=r['token_id']))
write_tsv(LOCAL/'uppercase_mixed_contexts.tsv',contexts)
metadata=dict(evaluation_split='dev',test_tokens_opened=False,gold_UPOS_used_only_for_posthoc_diagnostics=True,
    subset_overlap=True,sentence_position='First cased integer-ID token within each gold sentence, including after uncased punctuation.',
    noninitial_common_population='Gold-lowercase, gold-UPOS NOUN or ADJ, not first cased token.',
    limits='PROPN is a corpus POS tag, not an independently adjudicated named-entity or brand annotation. Uppercase is a form class, not a claim that all such tokens are acronyms or emphasis. Populations overlap; do not sum counts.',
    sample=dict(unit='C exact-form error token',per_genre=50,total=len(sample),seed='linguistic-audit-20261206-{genre}',
                review_status='Pending contextual/human review; no semantic-category counts inferred from these samples.'),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    dev_conllu_sha256=hashlib.sha256((ROOT/'dataset/en_ewt-ud-dev.conllu').read_bytes()).hexdigest(),
    prediction_sha256={s:hashlib.sha256((data/f'{s}_dev_predictions.tsv').read_bytes()).hexdigest() for s in pred})
email_mixed=[i for i,r in enumerate(dev) if r['genre']=='email' and r['casing_label']=='mixed_case']
file_ids=[i for i in email_mixed if '@' not in dev[i]['original_token'] and
          re.search(r'\.(pdf|htm|html|xls|doc|txt)$',dev[i]['original_token'],re.I)]
address_ids=[i for i in email_mixed if '@' in dev[i]['original_token']]
metadata['email_mixed_forms']=dict(total=len(email_mixed),filename_tokens=len(file_ids),
    filename_C_errors=sum(pred['context_char'][i]['predicted_form']!=dev[i]['original_token'] for i in file_ids),
    address_tokens=len(address_ids),address_C_errors=sum(pred['context_char'][i]['predicted_form']!=dev[i]['original_token'] for i in address_ids),
    filename_rule='Gold mixed-case form without @ ending in .pdf/.htm/.html/.xls/.doc/.txt, case insensitive.',
    address_rule='Gold mixed-case form containing @; form-based proxy, not an email-address validation service.')
(OUT/'verification.json').write_text(json.dumps(metadata,indent=2)+'\n')
print('POPULATIONS:',json.dumps([r for r in summary if r['group']=='ALL']),flush=True)
print('EMAIL UPPERCASE:',json.dumps([r for r in terms if r['genre']=='email' and r['system']=='context_char'][:35]),flush=True)
print('250 errors sampled for review, without invented semantic labels.',flush=True)

