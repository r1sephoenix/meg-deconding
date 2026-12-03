"""Combine the better calibration with whole-recording matching and vary cohort size."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from brainmagick_calibration import CalibrationData, GridRule, OUT as CALIBRATION, corrected
from brainmagick_mps import ROOT, publish_json, read_json, run_lock_path
from brainmagick_retrieval_refinement import BALANCED_GRID, METRICS, OUT as PREVIOUS, balancing
from brainmagick_word_ranking import Rule
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_calibration_transfer'
CROWDS = (2,4,8)
SEED, DRAWS = 281134, 4


def restore(config):
    return GridRule(**{**config,'mixture':tuple(config['mixture'])})


def reference_subset(data, references, size, rng):
    ids = np.stack([rng.choice(np.flatnonzero(np.isin(data.people,references)&(data.people!=listener)),
                               size,replace=False)
                    for listener in data.people])
    selected = torch.as_tensor(ids,device=data.bg.device)
    return data.bg[selected].mean(1)


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            past = read_json(PREVIOUS/held/'comparison.json')
            cache = read_json(PREVIOUS/held/'cache.json')
            current = read_json(CALIBRATION/held/'comparison.json')
            if current['protocol']['previous']!=past['protocol'] or cache['cache_sha256']!=current['protocol']['cache']:
                raise ValueError(f'{held}: calibration sources differ')
            experiment = current['selected']
            if experiment not in current['calibration']:
                raise ValueError(f'{held}: this extension needs a closed-form selected correction')
            reference_ids = current['protocol']['references']
            selected = restore(current['calibration'][experiment])
            cohort = restore(current['calibration']['shared'])
            source = cache['protocol']['source']['source']
            pooling = Rule(**source['pooling'])
            participants = source['participants']
            protocol = {'calibration':current['protocol'],'rule':current['calibration'][experiment],
                        'other_cohort_rule':current['calibration']['shared'],'selected':experiment,
                        'code':sha(Path(__file__)),'seed':SEED,'draws':DRAWS,'cohort_sizes':list(CROWDS)}
            folder = OUT/held
            folder.mkdir(exist_ok=True)
            target = folder/'comparison.json'
            if target.exists():
                if read_json(target)['protocol']!=protocol:
                    raise ValueError(f'{held}: existing calibration transfer uses different inputs')
                continue
            if any(sha(Path(file))!=cache['cache_sha256'][part] for part,file in cache['files'].items()):
                raise ValueError(f'{held}: score cache changed')
            data = [CalibrationData(file,device,pooling) for part,file in cache['files'].items() if part!='test']
            tuning = [(d,corrected(d,d.shared(reference_ids),selected),d.with_pooling(selected)) for d in data]
            by_rule = {rule:np.mean([d.measure(balancing(z,rule,p.temperature),p).mean(0) for d,z,p in tuning],axis=0)
                       for rule in BALANCED_GRID}
            batch = max(by_rule,key=lambda rule:round(float(by_rule[rule].mean()),9))
            print(f'{held}: new whole-recording rule {batch}, validation {(100*by_rule[batch]).round(3)}',flush=True)
            del data,tuning
            clear_device_cache()
            test = CalibrationData(cache['files']['test'],device,pooling)
            narrow = test.shared(reference_ids)
            broad = test.shared(test.people)
            solo = corrected(test,narrow,selected)
            alternate = corrected(test,broad,selected)
            calibrated_pool = test.with_pooling(selected)
            shared_pool = test.with_pooling(cohort)
            results = {
                'selected':test.measure(solo,calibrated_pool,extras=True),
                'wide':test.measure(alternate,calibrated_pool,extras=True),
                'selected_whole':test.measure(balancing(solo,batch,calibrated_pool.temperature),calibrated_pool,extras=True),
                'wide_whole':test.measure(balancing(alternate,batch,calibrated_pool.temperature),calibrated_pool,extras=True),
                'shared_current':test.measure(corrected(test,narrow,cohort),shared_pool,extras=True),
                'shared_34':test.measure(corrected(test,broad,cohort),shared_pool,extras=True),
            }
            rng = np.random.default_rng(SEED)
            for size in CROWDS:
                results[f'shared_{size}'] = np.mean([
                    test.measure(corrected(test,reference_subset(test,reference_ids,size,rng),cohort),shared_pool,extras=True)
                    for _ in range(DRAWS)],axis=0)
            known = np.array([[current['test']['selected'][participants[i]][k] for k in METRICS]
                              for i in test.people])
            if not np.allclose(known,results['selected'],rtol=0.,atol=1e-6):
                raise ValueError(f'{held}: the selected single-window model did not reproduce')
            rows = {key:{participants[i]:dict(zip(METRICS,map(float,v),strict=True))
                         for i,v in zip(test.people,values,strict=True)} for key,values in results.items()}
            publish_json(target,{'protocol':protocol,'batch':batch,'test':rows,'test_windows':len(test.truth)})
            print(f'{held}: calibration transfer', {k:(100*v.mean(0)[:2]).round(3).tolist()
                                                     for k,v in results.items()},flush=True)
            del test,narrow,broad,solo,alternate
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
