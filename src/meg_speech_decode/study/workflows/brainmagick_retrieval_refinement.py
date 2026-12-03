"""Test single-window and whole-recording refinements of BrainMagick scores."""

from study_paths import clear_device_cache

import argparse
import fcntl
import itertools
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
from torch.nn import functional as F

from brainmagick_mps import publish_json, read_json, run_lock_path
from brainmagick_retrieval_cache import MODELS, OUT, SEED
from brainmagick_word_ranking import Rule, WordScores
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


METRICS = ('top1','top10','similar_top1','novel_top10','random16_top1')
BATCH_METRICS = METRICS[:2]
GROUPS = (1,2,4,8,16)
GROUP_DRAWS = 64


@dataclass(frozen=True)
class Configuration:
    mixture: tuple = (0.,0.,0.)
    reference: str = 'none'
    strength: float = 0.


BASE = Configuration()
ENSEMBLES = [Configuration(mixture=tuple(w if j==i else 0. for j in range(3)))
             for i in range(3) for w in (.25,.5,.75)]
ENSEMBLES += [Configuration(mixture=v) for v in ((.25,.25,0.),(.25,0.,.25),(0.,.25,.25),
                                                 (.25,.25,.25),(.0,.5,.25))]
REFERENCES = [Configuration(reference=key,strength=w)
              for key in ('mean','upper','variation') for w in (.15,.35,.65,1.)]
BALANCED_GRID = [(0,1.,0.),*(list(itertools.product((5,15),(.5,1.,2.),(.5,1.))))]


class MatrixData:
    def __init__(self, file, device, pooling):
        with np.load(file,allow_pickle=False) as saved:
            fields = {k:saved[k] for k in saved.files}
        self.current = torch.as_tensor(fields['scores'][:,0],device=device)
        self.spread = self.current.std(-1,keepdim=True).clamp_min(1e-6)
        self.center = self.current.mean(-1,keepdim=True)
        self.changes = []
        for j in range(1,len(MODELS)):
            values = torch.as_tensor(fields['scores'][:,j],device=device)
            standardized = (values-values.mean(-1,keepdim=True))/values.std(-1,keepdim=True).clamp_min(1e-6)
            self.changes.append(standardized*self.spread+self.center-self.current)
        self.bg = torch.as_tensor(fields['background'],device=device)
        self.bg = self.bg-self.bg.mean(-1,keepdim=True)
        self.labels = torch.as_tensor(fields['labels'],device=device)
        self.truth = torch.as_tensor(fields['truth'],device=device)
        self.true_form = self.labels[self.truth]
        self.hard = torch.as_tensor(fields['hard'],device=device)
        self.random = torch.as_tensor(fields['random'],device=device)
        self.novel = fields['novel']
        self.weights = fields['weights']
        self.people = fields['people']
        self.word = WordScores(self.labels,F.one_hot(self.labels).float())
        self.pooling = pooling

    def combine(self, cfg):
        x = self.current
        for w,change in zip(cfg.mixture,self.changes,strict=True):
            if w:
                x = x+w*change
        if cfg.strength:
            key = ('mean','upper','variation').index(cfg.reference)
            x = x-cfg.strength*self.spread*self.bg[:,key,None,:]
        return x

    def set_accuracy(self, order, indices=None):
        true = self.true_form if indices is None else self.true_form[indices]
        weights = self.weights if indices is None else self.weights[indices]
        weights = weights/weights.sum()
        result = (order==true[:,None]).cpu().numpy()
        return np.stack((result[...,0] @ weights,result.any(-1) @ weights),axis=-1)

    def summary(self,scores,extras=False):
        order = self.word.order(scores,self.pooling)
        correct = (order==self.true_form[:,None]).cpu().numpy()
        values = [correct[...,0] @ self.weights,correct.any(-1) @ self.weights]
        if extras:
            matched = scores.gather(-1,self.truth[:,None].expand(len(self.people),-1,-1))
            harder = scores.gather(-1,self.hard.expand(len(self.people),-1,-1))
            random = scores.gather(-1,self.random.expand(len(self.people),-1,-1))
            if not self.novel.any():
                raise ValueError('A test story lacks novel word forms')
            novel_weight = self.weights[self.novel]/self.weights[self.novel].sum()
            values.extend(((harder<matched).all(-1).cpu().numpy() @ self.weights,
                           correct.any(-1)[:,self.novel] @ novel_weight,
                           (random<matched).all(-1).cpu().numpy() @ self.weights))
        return np.stack(values,axis=1)


def select(data):
    cache = {}

    def score(cfg):
        if cfg not in cache:
            cache[cfg] = np.mean([d.summary(d.combine(cfg)).mean(0) for d in data],axis=0)
        return cache[cfg]

    def pick(options):
        return max([BASE,*options],key=lambda o:round(float(score(o).mean()),10))

    expert = pick(ENSEMBLES)
    usage = pick(REFERENCES)
    hybrids = list(dict.fromkeys((expert,usage,replace(usage,mixture=expert.mixture))))
    strong = pick(hybrids)
    return {'ensemble':expert,'reference':usage,'single':strong},score(BASE),{
        name:score(config).tolist() for name,config in [('ensemble',expert),('reference',usage),('single',strong)]
    }


def balancing(scores,config,temperature):
    cycles, softness, strength = config
    if not cycles:
        return scores
    base = scores/(temperature*softness)
    base = base-base.amax(-1,keepdim=True)
    potential = torch.zeros_like(base[...,0,:])
    for i in range(cycles):
        rows = torch.logsumexp(base+potential[...,None,:],dim=-1,keepdim=True)
        potential = -torch.logsumexp(base-rows,dim=-2)
    return scores+(temperature*softness*strength)*potential[...,None,:]


def assignment_order(data,scores):
    current = data.word.order(scores,data.pooling)
    result = []
    for a,b in zip(scores.cpu().numpy(),current.cpu().numpy(),strict=True):
        rows, chosen = linear_sum_assignment(a,maximize=True)
        first = data.labels[torch.as_tensor(chosen,device=scores.device)].cpu().numpy()
        compact = []
        for priority, guesses in zip(first,b,strict=True):
            compact.append(np.r_[priority,guesses[guesses!=priority]][:10])
        result.append(compact)
    return torch.as_tensor(np.asarray(result),device=scores.device)


def choose_balanced(sets,confs):
    scored = [(s,s.combine(confs['single'])) for s in sets]
    scores = {}
    for rule in BALANCED_GRID:
        scores[rule] = np.mean([s.summary(balancing(table,rule,s.pooling.temperature)).mean(0)
                                for s,table in scored],axis=0)
    best = max(scores,key=lambda rule:round(float(scores[rule].mean()),10))
    return best,{str(k):v.tolist() for k,v in scores.items()}


def people_groups(data, raw):
    rng = np.random.default_rng(SEED)
    standard = (raw-raw.mean(-1,keepdim=True))/raw.std(-1,keepdim=True).clamp_min(1e-6)
    scale = raw.std(-1,keepdim=True).mean(0)
    aggregate = {'1':data.summary(raw).tolist()}
    for size in GROUPS[1:]:
        samples = np.stack([np.sort(rng.choice(len(raw),size,replace=False)) for _ in range(GROUP_DRAWS)])
        values = []
        for j in range(0,len(samples),4):
            indices = torch.as_tensor(samples[j:j+4],device=raw.device)
            batch = standard[indices].mean(1)*scale
            values.extend(data.set_accuracy(data.word.order(batch,data.pooling)).tolist())
        aggregate[str(size)] = values
    return aggregate


def run(stories):
    device = requested_device('mps')
    torch.set_num_threads(3)
    with run_lock_path(OUT/'reranking').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            work = OUT/held
            meta = read_json(work/'cache.json')
            past = meta['protocol']['source']['source']
            pooling = Rule(**past['pooling'])
            protocol = {'score_extraction':meta['protocol'],'files':meta['cache_sha256'],
                        'code':sha(Path(__file__)),'group_draws':GROUP_DRAWS}
            target = work/'comparison.json'
            if target.exists():
                if read_json(target)['protocol']!=protocol:
                    raise ValueError(f'{held}: incompatible score refinement')
                continue
            if any(sha(Path(path))!=meta['cache_sha256'][s] for s,path in meta['files'].items()):
                raise ValueError(f'{held}: score cache changed')
            valid = [MatrixData(p,device,pooling) for key,p in meta['files'].items() if key!='test']
            confs, baseline, selected = select(valid)
            batch,batch_grid = choose_balanced(valid,confs)
            print(f'{held}: validation independent {baseline} → {selected}, '
                  f'whole recording {batch}, {batch_grid[str(batch)]}',flush=True)
            del valid
            clear_device_cache()
            data = MatrixData(meta['files']['test'],device,pooling)
            tables = {name:data.combine(cfg) for name,cfg in [('baseline',BASE),*confs.items()]}
            statistics = {name:data.summary(m,extras=True) for name,m in tables.items()}
            original,together = tables['single'],balancing(tables['single'],batch,pooling.temperature)
            batch_scores = {'balanced':data.summary(together),
                            'unique':data.set_accuracy(assignment_order(data,together)),
                            'shuffled_windows':data.summary(together.roll(1,dims=1))}
            group_data = people_groups(data,original)

            def test_mapping(values,fields):
                return {name:{past['participants'][int(p)]:dict(zip(fields,map(float,row),strict=True))
                              for p,row in zip(data.people,scores,strict=True)} for name,scores in values.items()}

            result = {'protocol':protocol,'calibration':{k:asdict(v) for k,v in confs.items()},
                      'batch_calibration':batch,'validation':{'baseline':baseline.tolist(),
                                                             'single':selected,'batch_options':batch_grid},
                      'test':test_mapping(statistics,METRICS),
                      'whole_recording':test_mapping(batch_scores,BATCH_METRICS),
                      'groups':group_data,'test_windows':len(data.truth)}
            publish_json(target,result)
            print(f'{held}: independent', {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in statistics.items()},
                  'whole recording',{k:(100*v.mean(0)).round(3).tolist() for k,v in batch_scores.items()},
                  'groups',{k:(100*np.mean(v,axis=0)).round(3).tolist() for k,v in group_data.items()},flush=True)
            del data,tables,original,together
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
