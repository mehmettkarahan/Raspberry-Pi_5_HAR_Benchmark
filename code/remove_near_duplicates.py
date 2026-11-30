#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay the recorded manual near-duplicate decisions (20 removals, 3 false positives).
Preserves the original 12,489-image split and writes a separate 12,469-image dataset.
The original 23-pair dHash audit can optionally be supplied with --audit.
The final dataset is verified against the archived SHA-256 manifest.
This script replays the decisions; it does not claim a new manual review.
"""
from pathlib import Path
from collections import Counter
import argparse, csv, hashlib, json, shutil, tempfile

HOME = Path.home() / 'Desktop'
SOURCE = HOME / 'har_sci_clean'
FINAL = HOME / 'har_sci_final'
MANIFEST = Path(__file__).resolve().parents[1] / 'dataset' / 'manifest' / 'split_manifest.csv'
SPLITS = ('train', 'validation', 'test')
EXT = {'.jpg', '.jpeg', '.png', '.bmp'}
EXPECTED = {'train': 8742, 'validation': 1866, 'test': 1861}

# Anahtar = yeni veri setine ALINMAYACAK varyant; deger = korunacak ornek.
# Yalnizca kullanicinin gonderdigi 23 ciftin gorsel incelemesindeki 20 eslesme.
REMOVE = {
    'test/calling/Image_2391.jpg': 'train/calling/Image_283.jpg',
    'test/calling/Image_3636.jpg': 'train/calling/Image_9290.jpg',
    'test/dancing/Image_5738.jpg': 'train/dancing/Image_3635.jpg',
    'test/fighting/Image_5632.jpg': 'train/fighting/Image_12537.jpg',
    'test/hugging/Image_9935.jpg': 'train/hugging/Image_10248.jpg',
    'test/hugging/Image_9216.jpg': 'train/hugging/Image_8175.jpg',
    'test/laughing/Image_7133.jpg': 'train/laughing/Image_12464.jpg',
    'test/texting/Image_7092.jpg': 'train/texting/Image_3654.jpg',
    'test/using_laptop/Image_9330.jpg': 'train/using_laptop/Image_2220.jpg',
    'validation/cycling/Image_8357.jpg': 'train/cycling/Image_11101.jpg',
    'validation/fighting/Image_11102.jpg': 'train/fighting/Image_3560.jpg',
    'test/fighting/Image_3418.jpg': 'validation/fighting/Image_12391.jpg',
    'validation/fighting/Image_7078.jpg': 'train/fighting/Image_7674.jpg',
    'validation/hugging/Image_1737.jpg': 'train/hugging/Image_11479.jpg',
    'validation/running/Image_307.jpg': 'train/running/Image_10346.jpg',
    'test/sleeping/Image_2471.jpg': 'validation/sleeping/Image_11130.jpg',
    'test/sleeping/Image_5513.jpg': 'validation/sleeping/Image_12457.jpg',
    'validation/sleeping/Image_12479.jpg': 'train/sleeping/Image_9712.jpg',
    'validation/texting/Image_10168.jpg': 'train/texting/Image_121.jpg',
    'validation/texting/Image_11579.jpg': 'train/texting/Image_3897.jpg',
}
# Bunlar yalnizca dHash'in yanlis isaretledigi uc farkli goruntu ciftidir.
FALSE_ALARMS = [
    ('train/fighting/Image_11187.jpg', 'validation/fighting/Image_4709.jpg'),
    ('train/laughing/Image_2104.jpg', 'validation/laughing/Image_9834.jpg'),
    ('test/calling/Image_10936.jpg', 'validation/laughing/Image_9958.jpg'),
]

def pair(a, b):
    return tuple(sorted((a, b)))

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def csvwrite(path, fieldnames, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

def main():
    global SOURCE, FINAL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--destination', type=Path, default=FINAL)
    parser.add_argument('--audit', type=Path, help='Optional original 23-pair audit CSV')
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    args = parser.parse_args()
    SOURCE = args.source.expanduser().resolve()
    FINAL = args.destination.expanduser().resolve()
    if FINAL.exists():
        raise RuntimeError(f'Destination already exists: {FINAL}')
    if not SOURCE.is_dir():
        raise RuntimeError(f'Source dataset not found: {SOURCE}')
    if args.audit is not None:
        with args.audit.open(encoding='utf-8-sig', newline='') as f:
            candidates = list(csv.DictReader(f))
        expected_pairs = {pair(a,b) for a,b in REMOVE.items()}
        expected_pairs.update(pair(a,b) for a,b in FALSE_ALARMS)
        found_pairs = [pair(r['image_a'], r['image_b']) for r in candidates]
        if len(candidates) != 23 or len(set(found_pairs)) != 23 or set(found_pairs) != expected_pairs:
            raise RuntimeError('The supplied audit does not match the recorded 23 pairs.')
    with args.manifest.open(encoding='utf-8-sig', newline='') as f:
        manifest_rows = list(csv.DictReader(f))
    expected_hashes = {r['relative_path']:r['sha256'] for r in manifest_rows}
    if len(manifest_rows) != 12469 or len(expected_hashes) != 12469:
        raise RuntimeError('Unexpected final manifest size.')
    if len(REMOVE) != 20 or len({pair(a,b) for a,b in REMOVE.items()}) != 20:
        raise RuntimeError('Silinecek 20 cift dogrulanamadi.')
    files = {}
    classes = None
    counts_before = Counter()
    for split in SPLITS:
        folder = SOURCE / split
        names = {p.name for p in folder.iterdir() if p.is_dir()}
        if classes is None: classes = names
        if classes != names or len(names) != 15:
            raise RuntimeError(f'15 sinif klasoru {split} altinda eksik/fazla.')
        for label in sorted(names):
            for p in sorted((folder / label).iterdir()):
                if not p.is_file() or p.suffix.lower() not in EXT:
                    raise RuntimeError(f'Beklenmeyen dosya: {p}')
                rel = p.relative_to(SOURCE).as_posix()
                files[rel] = p
                counts_before[split] += 1
        csvpath = SOURCE / f'{split}_labels.csv'
        with csvpath.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        from_csv = Counter((r['filename'], r['label']) for r in rows)
        from_dir = Counter((Path(k).name, Path(k).parts[1]) for k in files if k.startswith(split + '/'))
        if from_csv != from_dir:
            raise RuntimeError(f'{split} CSV etiketleri mevcut dosyalari dogrulamadi.')
    if len(files) != 12489 or counts_before != Counter({'train':8742,'validation':1874,'test':1873}):
        raise RuntimeError(f'Kaynak beklenen 12489 goruntu degil: {counts_before}')
    if not all(x in files for x in list(REMOVE) + list(REMOVE.values())):
        raise RuntimeError('20 ciftteki kaynak dosyalardan biri bulunamadi.')
    for rem, keep in REMOVE.items():
        if Path(rem).parts[1] != Path(keep).parts[1]:
            raise RuntimeError(f'Etiket cakismasi: {rem} != {keep}')
    if not all(a in files and b in files for a,b in FALSE_ALARMS):
        raise RuntimeError('Uc false-positive ciftin dosyalari bulunamadi.')
    chosen = {k: v for k,v in files.items() if k not in REMOVE}
    counts_after = Counter(p.split('/')[0] for p in chosen)
    if len(chosen) != 12469 or dict(counts_after) != EXPECTED:
        raise RuntimeError(f'Kalan dosya sayilari uyusmadi: {dict(counts_after)}')

    if set(chosen) != set(expected_hashes):
        raise RuntimeError('Resulting paths do not match the recorded final split.')
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='har_visual_review_', dir=FINAL.parent))
    try:
        outputs = {s: [] for s in SPLITS}
        hashes = set()
        for rel, src in sorted(chosen.items()):
            if not src.is_file(): raise RuntimeError(f'Kaynak dosya yok: {src}')
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            h1, h2 = digest(src), digest(dst)
            if h1 != h2 or h2 != expected_hashes[rel]:
                raise RuntimeError('Image hash does not match the recorded final split: ' + rel)
            if h2 in hashes: raise RuntimeError('Beklenmeyen SHA256 tekrar: ' + rel)
            hashes.add(h2)
            split,label,name = Path(rel).parts
            outputs[split].append({'filename':name, 'label':label})
        for split in SPLITS:
            csvwrite(stage / f'{split}_labels.csv', ['filename','label'], outputs[split])
        rows = [{'removed_relative_path':a, 'retained_relative_path':b,
                 'reason':'same_source_photo_manual_visual_review'} for a,b in sorted(REMOVE.items())]
        csvwrite(stage / 'visual_removed_20_pairs.csv', list(rows[0]), rows)
        csvwrite(stage / 'visual_false_alarms_3_pairs.csv', ['image_a','image_b'],
                 [dict(image_a=a,image_b=b) for a,b in FALSE_ALARMS])
        meta = {
            'source_dataset':str(SOURCE), 'image_count_before':12489,
            'same_source_photo_variants_excluded':20,
            'image_count_final':12469, 'split_counts':EXPECTED,
            'manual_visual_review_false_alarms_kept':3,
            'existing_partitions_preserved':True,
            'source_subject_video_disjoint_not_verified':True,
            'note':'Only 20 visually confirmed source-photo variants removed. '
                   'Further video/subject overlap remains unverified.'
        }
        (stage / 'visual_review_report.json').write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
        if FINAL.exists():
            raise RuntimeError('Destination already exists; stopped.')
        stage.rename(FINAL)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print('\n[BASARILI] YENI VERI:', FINAL)
    print('[GORUNTU] 12469 = 8742 train + 1866 validation + 1861 test')
    print('[KAYNAK] Orijinal har ve har_sci_clean KORUNDU')
    print('Next: set HAR_DIR to the prepared dataset and run train_models.py --prepare-only')

if __name__ == '__main__':
    main()
