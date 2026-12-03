"""Shared stimulus annotations and audited MEG time grid for linguistic analyses."""

from study_paths import ANNOTATIONS

from pathlib import Path

import numpy as np

from brainmagick_mps import ROOT, WAVS, read_json
from content_annotations import CODES, OUT as CONTENT, records, word_records
from retest_lexical_mtrf import CACHE, RATE
from retest_phone_qc import SOURCE, phone, sha


OUT = ROOT/'linguistic_meg'
STORIES = tuple(WAVS)
BIRCH_TRAIN = tuple(s for s in STORIES if s!='birch')
QUALIFIED = {'birch_in_training':BIRCH_TRAIN,'all_stories':STORIES}


def phonetic(label):
    return phone(label.replace('ʑ','ɕ'))


def corpus():
    audit = read_json(CONTENT/'data_audit.json')
    bank = CONTENT/'annotations.npz'
    if sha(bank) != audit['annotation_bank_sha256']:
        raise ValueError('Content-word selection has changed')
    data, hashes = {}, {}
    with np.load(bank,allow_pickle=False) as selection:
        for s,code in CODES.items():
            path = ANNOTATIONS/f'{code}_phoneme_alignment_MFA_largelex_metrics.csv'
            sig = sha(path)
            if sig != audit['source_files_sha256'][path.name]:
                raise ValueError(f'Phoneme annotation has changed for {s}')
            hashes[s] = sig
            by_index = dict(zip(selection[f'{s}_word_idx'].tolist(),selection[f'{s}_lemmas'].tolist(),strict=True))
            data[s] = []
            for start,end,form,idx,rows in word_records(records(path),code):
                valid = [r for r in rows if r['is_spn']=='False']
                data[s].append({'start':start,'end':end,'word':form,'idx':idx,'rows':rows,
                                'lemma':by_index.get(idx),'frequency':float(rows[0]['word_frequency_external_log2']),
                                'phones':tuple(phonetic(p['phone']) for p in valid),
                                'phone_starts':tuple(float(p['phone_start']) for p in valid)})
    return data, hashes


def signals(companion_grid=None):
    y, roster, channels = {}, None, None
    for s in STORIES:
        path = CACHE/f'{s}.npy'
        header = path.with_suffix('.json')
        if header.is_file() or companion_grid is None:
            info = read_json(header)
        else:
            companion = read_json(companion_grid / f'{s}.json')
            info = dict(rate=companion['rate'], participants=companion['people'],
                        channels=companion['channels'], samples=companion['length'])
        if info['rate']!=RATE or (roster is not None and (roster!=info['participants'] or channels!=info['channels'])):
            raise ValueError(f'Invalid aligned sensor grid for {s}')
        roster,channels = info['participants'],info['channels']
        x = np.load(path,mmap_mode='r',allow_pickle=False)
        if x.shape != (info['samples'],len(roster)*len(channels)) or x.dtype!=np.float32:
            raise ValueError(f'Unexpected aligned array shape for {s}')
        y[s]=x
    if len(set(roster))!=35:
        raise ValueError('Expected the common 35-person cohort')
    return y,roster,channels
