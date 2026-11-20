"""Install one portable official Tectonic build inside ignored output/tools."""
from pathlib import Path
import hashlib
import json
import re
import urllib.request
import zipfile
root=Path(__file__).resolve().parent/'output/tools/tectonic'
root.mkdir(parents=True,exist_ok=True)
request=urllib.request.Request('https://api.github.com/repos/tectonic-typesetting/tectonic/releases?per_page=100',headers={'User-Agent':'final-project-report-builder'})
with urllib.request.urlopen(request,timeout=30) as response:releases=json.load(response)
choices=[(r,a) for r in releases if re.fullmatch(r'tectonic@\d+\.\d+\.\d+',r['tag_name']) and not r['prerelease']
         for a in r['assets'] if a['name'].endswith('x86_64-pc-windows-msvc.zip')]
assert choices
release,asset=choices[0]
assert asset['size']<50*1024**2
archive=root/asset['name']
if not archive.exists():urllib.request.urlretrieve(asset['browser_download_url'],archive)
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
assert archive.stat().st_size==asset['size']
if asset.get('digest'):assert asset['digest']=='sha256:'+digest
with zipfile.ZipFile(archive) as bundle:
    for member in bundle.infolist():assert (root/member.filename).resolve().is_relative_to(root.resolve())
    bundle.extractall(root)
(root/'download.json').write_text(json.dumps({'url':asset['browser_download_url'],'sha256':digest,'tag':release['tag_name']},indent=2))
print(json.dumps({'tectonic_installed':1,'bytes':asset['size']}))
