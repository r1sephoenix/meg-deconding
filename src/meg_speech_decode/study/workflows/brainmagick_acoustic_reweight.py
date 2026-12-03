"""Tune the spectral weights of the learned compact acoustic readout."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from brainmagick_audio_projection import OUT as ACOUSTICS
from brainmagick_compact_phonetics import EvaluationBank, METRICS, compact
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, standard
from brainmagick_mps import BATCH, ROOT, Inputs, publish_json, read_json, run_lock_path
from brainmagick_retrieval_cache import load_current
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha
from torch.nn import functional as F


OUT = ROOT/'brainmagick_acoustic_reweight'
SPECTRA = {'p35':(.35,0),'p45':(.45,0),'p55':(.55,0),'p70':(.70,0),'p45_skip1':(.45,1)}
WEIGHTS = (.25,.50,.75,1.)


def spectral_weights(basis):
    scale = basis.norm(dim=0)
    changes = {}
    for mode,(power,drop) in SPECTRA.items():
        weights = scale.pow(4*power-1)
        weights[:drop] = 0.
        changes[mode] = weights
    return changes


class WeightedBank(EvaluationBank):
    def __init__(self,fold,rows,metadata,mean,basis,alpha,pooling,weights):
        super().__init__(fold,rows,metadata,mean,basis,alpha,pooling)
        self.weights_in_space = weights
        compact_bank = {name:[] for name in weights}
        for start in range(0,len(rows),BATCH):
            q = compact(fold.y(self.rows[start:start+BATCH]),mean,basis)
            for name,d in weights.items():
                compact_bank[name].append(F.normalize((q*d).flatten(1),dim=1))
        self.alternatives = {name:torch.cat(values) for name,values in compact_bank.items()}

    @torch.no_grad()
    def views(self,fold,parent,learned,head_fraction,p):
        raw,initial,spread,fixed = self.features(fold,parent,p)
        changed = torch.cat([learned(raw[i:i+BATCH]) for i in range(0,len(raw),BATCH)])
        legacy = (1-head_fraction)*fixed+head_fraction*standard(changed.flatten(1) @ self.compact_audio.T)
        base = initial+head_fraction*self.alpha*spread*(standard(changed.flatten(1) @ self.compact_audio.T)-fixed)
        result = {name:self.alpha*spread*(self.score(raw,changed,d,name,head_fraction)-legacy)
                  for name,d in self.weights_in_space.items()}
        return base,result

    def score(self,a,b,d,mode,q):
        known = standard((b*d).flatten(1) @ self.alternatives[mode].T)
        if q==1.:
            return known
        fixed = standard((a*d).flatten(1) @ self.alternatives[mode].T)
        return (1-q)*fixed+q*known


def evaluate(fold,parent,head,fraction,bank,people,configs,novel=None):
    measured = {name:[] for name in configs}
    for p in people:
        value,deltas = bank.views(fold,parent,head,fraction,p)
        for name,(spectrum,weight) in configs.items():
            z = value+weight*deltas[spectrum] if weight else value
            measured[name].append(bank.quality(z,novel))
    return {name:np.asarray(v) for name,v in measured.items()}


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotations,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    forms = {(s,x):w for rows in trials.values() for s,x,w in rows}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            parent,head,mean,basis,alpha,fraction,pooling,_,old = load_current(fold)
            source = old['protocol']['source']
            protocol = {'source':old['protocol'],'readout':old['selected'][old['best']['full']],
                        'code':sha(Path(__file__)),'powers':{k:list(v) for k,v in SPECTRA.items()},
                        'weights':list(WEIGHTS)}
            if source['annotations']!=annotations or source['phone_files']!=phones:
                raise ValueError('The strongest model uses different annotations')
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError('Existing result uses a different acoustic reweighting experiment')
                continue
            weights = spectral_weights(basis)
            configs = {'baseline':('baseline',0.)}
            configs.update({f'{mode}:{w}':(mode,w) for mode in weights for w in WEIGHTS})
            people = [inputs.roster.index(p) for p in source['validation_people']]
            validation = []
            for story in fold.split_counts:
                entries = [(s,t,forms[s,t]) for s,t in fold.validation if s==story]
                bank = WeightedBank(fold,entries,metadata,mean,basis,alpha,pooling,weights)
                validation.append(evaluate(fold,parent,head,fraction,bank,people,configs))
                del bank
            averaged = {k:np.mean([v[k].mean(0) for v in validation],axis=0) for k in configs}
            choice = max(configs,key=lambda k:round(float(averaged[k][:2].mean()),10))
            print(f'{held}: spectral reweighting on validation',configs[choice],
                  (100*averaged['baseline']).round(3),(100*averaged[choice]).round(3),flush=True)
            selected = {'baseline':configs['baseline'],'spectral':configs[choice]}
            active = {k:v for k,v in weights.items() if k==configs[choice][0]}
            seen = {forms[x] for x in fold.train}
            novel = np.array([w not in seen for _,_,w in fold.test])
            bank = WeightedBank(fold,fold.test,metadata,mean,basis,alpha,pooling,active)
            results = evaluate(fold,parent,head,fraction,bank,range(len(inputs.roster)),selected,novel)
            known = old['test'][old['best']['full']]
            expected = np.array([[known[p][k] for k in METRICS] for p in inputs.roster])
            if not np.allclose(expected,results['baseline'],atol=1e-6,rtol=0):
                raise ValueError(f'{held}: current model did not reproduce')
            data = {key:{p:dict(zip(METRICS,map(float,r),strict=True))
                          for p,r in zip(inputs.roster,value,strict=True)} for key,value in results.items()}
            publish_json(path,{'protocol':protocol,'selected':selected['spectral'],'test':data,
                               'validation':{k:v.tolist() for k,v in averaged.items()},
                               'test_windows':len(fold.test)})
            print(f'{held}: acoustic reweighting',
                  {k:(100*v.mean(0)).round(3).tolist() for k,v in results.items()},flush=True)
            del bank,parent,head
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
