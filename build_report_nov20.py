"""Compile the original ACMsmall draft, render every page and record source hashes."""
from pathlib import Path
import hashlib
import json
import subprocess
import pymupdf
from colab_transport import wsl_path
root=Path(__file__).resolve().parent
out=root/'output/pdf';out.mkdir(parents=True,exist_ok=True)
images=root/'tmp/pdfs';images.mkdir(parents=True,exist_ok=True)
tool=root/'output/tools/tectonic/tectonic.exe'
result=subprocess.run([str(tool),'--keep-logs','--outdir',str(out),'report_nov20.tex'],cwd=root,
    capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=600)
(out/'build.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
assert result.returncode==0
pdf=out/'report_nov20.pdf'
with pymupdf.open(pdf) as document:
    pages=len(document)
    assert 1<=pages<=8 and all(len(p.get_text())>100 for p in document)
subprocess.run(['wsl','-d','Ubuntu','--','pdftoppm','-scale-to','1400','-png',wsl_path(pdf),wsl_path(images/'report_nov20')],check=True)
files=['report_nov20.tex','report_cases_eight.tex','output/report_evidence/numeric_cases_eight.json','GPU_NOV20_RESULTS.json']
meta={'pages':pages,'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest(),
      'sources':{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files},
      'status':'working draft; pending completed export, Kaggle comparisons and final numerical refresh',
      'contains_review_excerpts':False,'visual_review_complete':False}
(out/'report_receipt.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps({'report_compiled':1,'pages':pages,'hbox_warnings':(result.stdout+result.stderr).count('Overfull \\hbox')}))
