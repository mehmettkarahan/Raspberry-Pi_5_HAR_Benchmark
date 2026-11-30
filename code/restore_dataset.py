#!/usr/bin/env python3
"""Restore the exact recorded final split using locally acquired source images.
No source files are modified. Does not perform a new random split.
"""
import argparse,csv,hashlib,shutil,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
EXT={'.jpg','.jpeg','.png','.bmp'}
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('source',type=Path,help='Folder containing original images (recursive scan)')
 parser.add_argument('destination',type=Path,help='New folder; must not exist')
 parser.add_argument('--manifest',type=Path,default=ROOT/'dataset'/'manifest'/'split_manifest.csv')
 args=parser.parse_args();src=args.source.resolve();dest=args.destination.resolve()
 if not src.is_dir():raise SystemExit('Source folder not found')
 if dest.exists():raise SystemExit('Destination already exists; no files overwritten')
 with args.manifest.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 wanted={r['sha256']:r for r in rows}
 if len(wanted)!=len(rows) or len({r['relative_path'] for r in rows})!=len(rows):raise SystemExit('Invalid manifest: duplicate records')
 for r in rows:
  p=Path(r['relative_path'])
  if p.is_absolute() or len(p.parts)!=3 or '..' in p.parts or p.parts!=(r['split'],r['label'],r['filename']) or r['split'] not in ('train','validation','test'):
   raise SystemExit('Invalid manifest path')
 found={}
 for p in sorted(src.rglob('*')):
  if p.is_file() and p.suffix.lower() in EXT:
   h=digest(p)
   if h in wanted:found.setdefault(h,p)
 missing=set(wanted)-set(found)
 if missing:raise SystemExit(f'{len(missing)} required image hashes missing. Nothing copied.')
 dest.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(prefix='har_restore_',dir=dest.parent) as temp:
  stage=Path(temp)/'dataset';stage.mkdir()
  for r in rows:
   p=stage/r['relative_path'];p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(found[r['sha256']],p)
   if digest(p)!=r['sha256']:raise RuntimeError(f'Copy failed: {p}')
  for split in ('train','validation','test'):
   with (stage/f'{split}_labels.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['filename','label']);w.writeheader();w.writerows({k:r[k] for k in ('filename','label')} for r in rows if r['split']==split)
  if dest.exists():raise RuntimeError('Destination exists; stopped')
  stage.rename(dest)
 print(f'Restored {len(rows)} images at {dest} with matching SHA-256 hashes.')
if __name__=='__main__':main()
