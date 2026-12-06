"""Prepare only original train/dev working files for local demo fitting."""
from pathlib import Path
import hashlib,json
from preprocess import iter_conllu_tokens,write_token_file
def main():
    root=Path(__file__).resolve().parents[1]
    expected=json.loads((root/'results/ablation/run_metadata.json').read_text())['data_sha256']
    out=root/'data/processed';out.mkdir(parents=True,exist_ok=True)
    for split in ('train','dev'):
        source=root/'dataset'/f'en_ewt-ud-{split}.conllu'
        path=out/f'tokens_{split}.tsv'
        stats=write_token_file(iter_conllu_tokens(source,split),path)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[path.name],path
        print(split,stats['sentences'],'sentences,',stats['tokens'],'tokens',flush=True)
if __name__=='__main__':main()

