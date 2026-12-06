"""Alignment and native-pipeline checks for the external comparator."""
import html,os,shutil,subprocess,tempfile,unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from external_moses import escape,decode,VENDOR
class MosesAdapterTests(unittest.TestCase):
    def test_escaping_restores_original_literals_once(self):
        forms=['a|b','<tag>','&amp;','&lt;','[x]',"'quoted'",'"x"']
        self.assertEqual([html.unescape(escape(w)) for w in forms],forms)
        self.assertNotIn('|',escape('a|b'))
    def test_alignment_rejects_lost_or_added_tokens(self):
        with self.assertRaises(AssertionError):decode('one\n',[['a','b']])
        with self.assertRaises(AssertionError):decode('one\ntwo\n',[['a']])
        self.assertEqual(decode('&amp;amp; x\n',[['a','b']]),['&amp;','x'])
    @unittest.skipUnless(shutil.which('perl'),'Perl is needed for the native comparator')
    def test_default_asr_then_detruecase_and_literal_tokens(self):
        env=dict(os.environ,PERL_HASH_SEED='0',PERL_PERTURB_KEYS='0')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);corpus=path/'train';model=path/'model'
            forms=['alpha','a|b','<tag>','&amp;','[x]','ordinary']
            corpus.write_text(' '.join(map(escape,forms))+'\n')
            subprocess.run(['perl',str(VENDOR/'train-truecaser.perl'),'--model',str(model),'--corpus',str(corpus)],env=env,check=True,capture_output=True)
            inp=' '.join(map(escape,forms))+'\n'
            raw=subprocess.run(['perl',str(VENDOR/'truecase.perl'),'--model',str(model),'--asr'],input=inp,text=True,capture_output=True,env=env,check=True).stdout
            final=subprocess.run(['perl',str(VENDOR/'detruecase.perl')],input=raw,text=True,capture_output=True,env=env,check=True).stdout
            a=decode(raw,[forms]);b=decode(final,[forms])
            self.assertEqual(a[0],'alpha');self.assertEqual(b[0],'Alpha')
            self.assertEqual([w.lower() for w in b],forms)
if __name__=='__main__':unittest.main()

