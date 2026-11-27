"""Fetch pinned public study metadata/tables for retrospective evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/cr9114_screening_v2/source'
API = 'https://api.github.com/repos/nicwulab/CR9114_LC_CDRH3_screen'


def fetch(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'DisorderFlow-retrospective-audit'})
    with urllib.request.urlopen(req, timeout=60) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', action='append', default=[])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    receipt_path = OUT/'repository.json'
    if receipt_path.exists():
        metadata = json.loads(receipt_path.read_text())
    else:
        commit = json.loads(fetch(API+'/commits/main'))['sha']
        metadata = {'repository': API.removeprefix('https://api.github.com/repos/'), 'commit': commit}
        receipt_path.write_text(json.dumps(metadata, indent=2)+'\n')
    commit = metadata['commit']
    tree_path = OUT/'tree.json'
    if not tree_path.exists():
        tree_path.write_bytes(fetch(API+f'/git/trees/{commit}?recursive=1'))
    tree = json.loads(tree_path.read_text())
    if tree.get('truncated'):
        raise ValueError('Repository inventory truncated')
    inventory = {r['path']: r for r in tree['tree'] if r['type'] == 'blob'}
    for name in args.file:
        if name not in inventory or inventory[name].get('size', 0) > 10000000:
            raise ValueError(f'Unknown or oversized file: {name}')
        dest = (OUT/name).resolve()
        if not dest.is_relative_to(OUT.resolve()):
            raise ValueError('Path escapes acquisition directory')
        url = f'https://raw.githubusercontent.com/{metadata["repository"]}/{commit}/{name}'
        if not dest.exists():
            data = fetch(url)
            if len(data) != inventory[name]['size']:
                raise ValueError('Downloaded size mismatch')
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        data = dest.read_bytes()
        blob_hash = hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if blob_hash != inventory[name]['sha']:
            raise ValueError('Pinned Git blob mismatch')
        dest.with_name(dest.name+'.receipt.json').write_text(json.dumps({
            'url': url, 'commit': commit, 'git_blob': blob_hash,
            'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}, indent=2)+'\n')
        print('Verified', name, len(data))
    if not args.file:
        print('Pinned commit', commit)
        for name, row in inventory.items():
            if name.startswith(('result/', 'ref/', 'code/')):
                print(name, row['size'])


if __name__ == '__main__':
    main()
