"""Package the verified private word run for authorized Colab compute; no data logs."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--destination', type=Path, required=True)
    a = p.parse_args()
    a.run = a.run.resolve()
    a.destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((a.run / 'fit_manifest.json').read_text())
    files = dict(manifest['artifacts'])
    files['fit_manifest.json'] = sha(a.run / 'fit_manifest.json')
    for name, expected in files.items():
        path = (a.run / name).resolve()
        assert path.is_relative_to(a.run) and sha(path) == expected
    archive = a.destination / 'words3_private.tar.gz'
    assert not archive.exists()
    with tarfile.open(archive, 'w:gz', compresslevel=1) as out:
        for name in sorted(files):
            out.add(a.run / name, arcname='runs/words_nov20_v1/' + name)
    parts = []
    with archive.open('rb') as f:
        while block := f.read(32 * 1024 * 1024):
            target = a.destination / ('words3_private.part%03d' % len(parts))
            assert not target.exists()
            target.write_bytes(block)
            parts.append({'name': target.name, 'size': len(block), 'sha256': sha(target)})
    receipt = {'archive_sha256': sha(archive), 'archive_size': archive.stat().st_size,
               'parts': parts, 'files': files, 'raw_datasets_included': False,
               'private_derived_tokens': True}
    (a.destination / 'words3_transfer.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({'word_transfer_ready': 1, 'bytes': archive.stat().st_size,
                      'files': len(files), 'parts': len(parts)}), flush=True)


if __name__ == '__main__':
    main()
