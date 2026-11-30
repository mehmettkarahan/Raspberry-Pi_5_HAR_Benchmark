#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Raspberry Pi 5 / SCI: make a NEW, SHA256-deduplicated, stratified dataset.

READ ONLY source: ~/Desktop/har/{train,validation,test}/<class>/image
NEW destination: ~/Desktop/har_sci_clean/{train,validation,test}/<class>/image

Preserves ALL original image and label files. Copies one image per content
(SHA256) into a deterministic 70/15/15 split by CLASS. Existing prior split
is replaced ONLY in the NEW output, because it leaked exact duplicates.

No subject/video IDs are available: this DOES NOT prove group-disjointness.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

SOURCE = Path.home() / 'Desktop' / 'har'
DESTINATION = Path.home() / 'Desktop' / 'har_sci_clean'
SPLIT_SEED = 42
EXPECTED_ORIGINAL_COUNTS = {'train':8820, 'validation':1890, 'test':1890}
EXPECTED_UNIQUE = 12489  # based on observed 110 SHA256 groups / 111 extra copies
CLASSES = (
    'calling','clapping','cycling','dancing','drinking','eating','fighting',
    'hugging','laughing','listening_to_music','running','sitting','sleeping',
    'texting','using_laptop',
)
ALLOWED = {'.jpg', '.jpeg', '.png', '.bmp'}
SPLITS = ('train','validation','test')


def sha256_file(path):
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_csv(path, rows, columns):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_original():
    records = []
    for split in SPLITS:
        folder = SOURCE / split
        if not folder.is_dir():
            raise FileNotFoundError(f'Klasor bulunamadi: {folder}')
        class_dirs = {p.name for p in folder.iterdir() if p.is_dir()}
        if class_dirs != set(CLASSES):
            raise ValueError(f'{split}: 15 sinif klasoru bekleniyor. ' 
                             f'Eksik: {sorted(set(CLASSES)-class_dirs)}, '
                             f'Fazla: {sorted(class_dirs-set(CLASSES))}')
        subset = []
        for label in CLASSES:
            class_dir = folder / label
            for path in sorted(class_dir.iterdir(), key=lambda x:x.name):
                if not path.is_file():
                    raise ValueError(f'Bilinmeyen alt klasor: {path}')
                if path.suffix.lower() not in ALLOWED:
                    raise ValueError(f'Desteklenmeyen dosya: {path}')
                subset.append({
                    'relative_path':path.relative_to(SOURCE).as_posix(),
                    'split':split, 'label':label, 'filename':path.name,
                    'sha256':sha256_file(path), 'size_bytes':path.stat().st_size
                })
        if len(subset) != EXPECTED_ORIGINAL_COUNTS[split]:
            raise ValueError(f'{split}: {len(subset)} dosya var, '
                             f'{EXPECTED_ORIGINAL_COUNTS[split]} bekleniyordu.')
        # Compare labels with the existing user-made CSV if present.
        csv_path = SOURCE / f'{split}_labels.csv'
        if csv_path.exists():
            with csv_path.open('r', encoding='utf-8-sig',newline='') as f:
                csv_rows = list(csv.DictReader(f))
            actual = [(r['filename'],r['label']) for r in subset]
            provided = [(r['filename'],r['label']) for r in csv_rows]
            if len(actual) != len(provided) or set(actual) != set(provided):
                raise ValueError(f'{csv_path.name} ile resim siniflari uyusmuyor.')
        records.extend(subset)
    return records


def make_clean_split(records, stage):
    by_hash = defaultdict(list)
    for record in records:
        by_hash[record['sha256']].append(record)
    duplicated = {digest:group for digest,group in by_hash.items()
                  if len(group) > 1}
    conflicting = [d for d,g in duplicated.items() if len({r['label'] for r in g}) > 1]
    if conflicting:
        raise RuntimeError(f'{len(conflicting)} tekrar grubu birden fazla sinifa '
                           'ait. Otomatik silme/bolme guvenli degil.')
    unique_count = len(by_hash)
    if unique_count != EXPECTED_UNIQUE:
        raise RuntimeError(f'Beklenen 12.489 benzersiz resim yerine {unique_count} '
                           'bulundu. Kaynak veri degismis olabilir. Durdu; '
                           'hicbir kaynak resim degistirilmedi.')
    # Choose one representative deterministically for each SHA256.
    priority = {'train':0, 'validation':1, 'test':2}
    reps_by_class = defaultdict(list)
    discarded = []
    audit_groups = []
    for digest, images in sorted(by_hash.items()):
        ordered = sorted(images, key=lambda r:(priority[r['split']],r['relative_path']))
        keep = ordered[0]
        reps_by_class[keep['label']].append(keep)
        if len(ordered) > 1:
            audit_groups.append({
                'sha256':digest, 'label':keep['label'], 'file_count':len(ordered),
                'source_splits':'+'.join(sorted({r['split'] for r in ordered})),
                'cross_split':int(len({r['split'] for r in ordered})>1),
                'representative':keep['relative_path']
            })
            for extra in ordered[1:]:
                discarded.append({
                    'sha256':digest,'label':keep['label'],
                    'kept_source_file':keep['relative_path'],
                    'not_copied_duplicate_file':extra['relative_path'],
                })

    rng = random.Random(SPLIT_SEED)
    counts = Counter()
    distribution = []
    output_rows = {s:[] for s in SPLITS}
    trace = []
    for label in CLASSES:
        reps = sorted(reps_by_class[label],key=lambda x:x['relative_path'])
        rng.shuffle(reps)
        n = len(reps)
        if n < 15:
            raise RuntimeError(f'Yetersiz sinif goruntusu: {label} ({n})')
        n_train, n_val = round(n*.70), round(n*.15)
        portions = {'train':reps[:n_train],
                    'validation':reps[n_train:n_train+n_val],
                    'test':reps[n_train+n_val:]}
        distribution.append({
            'class':label,'train':len(portions['train']),
            'validation':len(portions['validation']),
            'test':len(portions['test']), 'total':n
        })
        for split, chosen in portions.items():
            target_dir = stage / split / label
            target_dir.mkdir(parents=True,exist_ok=True)
            used_names = set()
            for rec in chosen:
                src = SOURCE / rec['relative_path']
                name = rec['filename']
                if name in used_names or (target_dir/name).exists():
                    name = f"{src.stem}_{rec['sha256'][:12]}{src.suffix}"
                used_names.add(name)
                dest = target_dir / name
                shutil.copy2(src, dest)
                if sha256_file(dest) != rec['sha256']:
                    raise IOError(f'Kopya dogrulamasi basarisiz: {dest}')
                counts[split]+=1
                output_rows[split].append({'filename':name,'label':label})
                trace.append({
                    'new_relative_path':dest.relative_to(stage).as_posix(),
                    'original_relative_path':rec['relative_path'],
                    'original_split':rec['split'],
                    'new_split':split,'label':label,'sha256':rec['sha256'],
                })

    if sum(counts.values()) != unique_count:
        raise RuntimeError('Kopyalanan goruntu sayisi tutmuyor!')
    hashes = [x['sha256'] for x in trace]
    if len(set(hashes)) != len(hashes):
        raise RuntimeError('Yeni veri bolumunde SHA256 tekrari kaldi!')
    for split, rows in output_rows.items():
        write_csv(stage/f'{split}_labels.csv',rows,['filename','label'])
    write_csv(stage/'source_to_clean_manifest.csv',trace,
              ['new_relative_path','original_relative_path','original_split',
               'new_split','label','sha256'])
    write_csv(stage/'exact_duplicate_groups_audit.csv',audit_groups,
              ['sha256','label','file_count','source_splits','cross_split',
               'representative'])
    write_csv(stage/'exact_duplicates_not_copied.csv',discarded,
              ['sha256','label','kept_source_file','not_copied_duplicate_file'])
    write_csv(stage/'class_distribution.csv',distribution,
              ['class','train','validation','test','total'])
    info = {
        'source':str(SOURCE),'destination':str(DESTINATION),
        'original_image_count':len(records),
        'original_split_counts':dict(EXPECTED_ORIGINAL_COUNTS),
        'sha256_unique_image_count':unique_count,
        'extra_duplicate_files_not_copied':len(discarded),
        'exact_duplicate_groups':len(audit_groups),
        'cross_split_exact_duplicate_groups_in_original':
            sum(g['cross_split'] for g in audit_groups),
        'new_split_counts':dict(counts),
        'split_seed':SPLIT_SEED,
        'split_method':'SHA256 unique; class-wise sorted then random.Random(42) shuffle; 70/15/15 rounded by class',
        'same_subject_or_source_video_disjoint_proven':False,
        'caveat':'Exact file duplicates removed. Similar images and subject/video overlap are NOT ruled out.',
        'original_files_modified':False,
    }
    (stage/'deduplication_report.json').write_text(
        json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    with (stage/'deduplication_report.txt').open('w',encoding='utf-8') as f:
        f.write('SCI DATASET / EXACT SHA256 DEDUPLICATION REPORT\n')
        f.write('='*56+'\n')
        for key,val in info.items():
            f.write(f'{key}: {val}\n')
        f.write('\nCLASS DISTRIBUTION:\n')
        for row in distribution:
            f.write(str(row)+'\n')
    return info


def main():
    global SOURCE, DESTINATION
    parser = argparse.ArgumentParser(description="Remove exact SHA-256 duplicates and create the fixed class-stratified split.")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    SOURCE = args.source.expanduser().resolve()
    DESTINATION = args.destination.expanduser().resolve()
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    if DESTINATION.exists():
        raise FileExistsError(f'{DESTINATION} zaten mevcut. Guvenlik geregi '
                              'uzerine yazilmadi. Mevcut dosyalari inceleyin.')
    stage = None
    try:
        print('[SOURCE / READ ONLY]',SOURCE,flush=True)
        records = read_original()
        print('[ORIGINAL] scanned',len(records),'image files',flush=True)
        stage = Path(tempfile.mkdtemp(prefix='har_sci_clean_staging_',
                                      dir=DESTINATION.parent))
        info = make_clean_split(records,stage)
        if DESTINATION.exists():
            raise FileExistsError(DESTINATION)
        os.rename(stage,DESTINATION)
        stage = None
        print('[SUCCESS] Clean dataset created:',DESTINATION,flush=True)
        print('[UNIQUE]',info['sha256_unique_image_count'],
              '[REMOVED FROM COPY]',info['extra_duplicate_files_not_copied'],flush=True)
        print('[SPLITS]',info['new_split_counts'],flush=True)
        print('[CAUTION] Source persons/videos may still overlap; inspect visual audit.',flush=True)
    finally:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)

if __name__=='__main__':
    main()

