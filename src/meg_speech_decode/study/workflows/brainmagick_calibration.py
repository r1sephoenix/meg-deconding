"""Compare personal, shared, and learned calibration of BrainMagick retrieval."""

from study_paths import clear_device_cache

import argparse
import fcntl
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_mps import ROOT, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_refinement import Configuration, METRICS, MatrixData, OUT as REFINEMENT
from brainmagick_word_ranking import Rule
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_calibration'
SEED, UPDATES, TRAIN_BATCH = 281131, 120, 48
FRACTIONS = (.25,.5,.75,1.)
FAMILIES = ('personal','shared','mixed','learned')
FEATURES = 15


@dataclass(frozen=True)
class GridRule:
    mixture: tuple
    personal: float
    strength: float
    estimate: str = 'upper'
    variance: float = 0.
    temperature: float = 1.
    count: float = 1.


class CalibrationData(MatrixData):
    def shared(self, reference_people):
        include = np.isin(self.people,reference_people)
        if np.count_nonzero(include)<2:
            raise ValueError('Shared calibration needs multiple reference listeners')
        index = torch.as_tensor(include,dtype=self.bg.dtype,device=self.bg.device)
        collection = self.bg[index.bool()].sum(0,keepdim=True)
        count = index.sum()-index
        return (collection-self.bg*index[:,None,None])/count[:,None,None]

    def with_pooling(self,rule):
        return Rule(temperature=self.pooling.temperature*rule.temperature,count=rule.count)

    def measure(self,table,pool=None,extras=False):
        if pool is None or pool==self.pooling:
            return self.summary(table,extras)
        initial = self.pooling
        try:
            self.pooling = pool
            return self.summary(table,extras)
        finally:
            self.pooling = initial


def mixture_score(data,rule):
    return data.combine(Configuration(mixture=rule.mixture))


def corrected(data,shared,rule):
    table = mixture_score(data,rule)
    if not rule.strength and not rule.variance:
        return table
    bg = rule.personal*data.bg+(1.-rule.personal)*shared
    if rule.estimate=='mean':
        offset = bg[:,0]
    elif rule.estimate=='tail_mean':
        offset = .7*bg[:,1]+.3*bg[:,0]
    else:
        offset = bg[:,1]
    centered = (table-data.center)/data.spread-rule.strength*offset[:,None,:]
    if rule.variance:
        centered = centered*(-rule.variance*bg[:,2,None,:]).clamp(-1.,1.).exp()
    return data.center+data.spread*centered


def choose_grid(splits,reference_profiles,previous):
    cache = {}

    def scores(rule):
        if rule not in cache:
            cache[rule] = np.mean([d.measure(corrected(d,r,rule),d.with_pooling(rule)).mean(0)
                                   for d,r in zip(splits,reference_profiles,strict=True)],axis=0)
        return cache[rule]

    def pick(options):
        return max(options,key=lambda o:round(float(scores(o).mean()),9))

    old = GridRule(previous.mixture,1.,previous.strength,previous.reference,count=splits[0].pooling.count)
    alternate_mixtures = (previous.mixture,(.25,.25,.25),(0.,0.,0.))
    alternate_mixtures = tuple(dict.fromkeys(alternate_mixtures))
    proposed = {'personal':(1.,),'shared':(0.,),'mixed':(.25,.50,.75)}
    candidates = {}
    for name,fractions in proposed.items():
        baseline = [old] if name=='personal' else []
        options = [GridRule(mix,a,k,count=old.count) for mix in alternate_mixtures
                   for a in fractions for k in (.0,.65,1.,1.25,1.5,1.8,2.2)]
        primary = pick([*baseline,*options])
        second = pick([primary,*[GridRule(primary.mixture,primary.personal,primary.strength,e,v,
                                          count=old.count)
                                 for e in ('upper','mean','tail_mean') for v in (.0,.3,.65)]])
        candidates[name] = pick([second,*[GridRule(second.mixture,second.personal,second.strength,second.estimate,
                                                  second.variance,t,c)
                                        for t in (.6,.8,1.,1.25,1.65) for c in (.75,1.,1.25)]])
    return candidates,{key:scores(rule).tolist() for key,rule in candidates.items()}


def expansion(data,pooled,anchor,person,query):
    original = data.current[person,query]
    spread = data.spread[person,query]
    scale_free = (original-data.center[person,query])/spread
    own = data.bg[person]
    shared = pooled[person]
    standardized = [signal[person,query]/spread for signal in data.changes]
    own_mean,own_upper,own_var = own.unbind(1)
    common_mean,common_upper,common_var = shared.unbind(1)
    margin = scale_free.topk(2,dim=1).values.diff(dim=1).neg()
    counts = data.word.log_count[data.labels].expand_as(original)
    features = (scale_free,*standardized,own_mean,own_upper,own_var,common_mean,common_upper,common_var,
                scale_free*own_var,scale_free*common_var,own_upper*margin,common_upper*margin,counts)
    return torch.stack(features,dim=2),spread,anchor[person,query]


class CalibrationHead(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind = kind
        self.net = nn.Linear(FEATURES,1) if kind=='linear' else nn.Sequential(
            nn.Linear(FEATURES,12),nn.SiLU(),nn.Linear(12,1))
        output = self.net if kind=='linear' else self.net[-1]
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)

    def forward(self,x):
        return self.net(x).squeeze(-1)


def objective(table,data,query):
    counts = data.word.log_count[data.labels]
    centered = table/data.pooling.temperature-data.pooling.count*counts
    correct = data.labels[None,:] == data.true_form[query,None]
    return (torch.logsumexp(centered,dim=1)
            -torch.logsumexp(centered.masked_fill(~correct,-torch.inf),dim=1)).mean()


def fit(splits,profiles,anchors,index,kind):
    device = splits[0].current.device
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    model = CalibrationHead(kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.008 if kind=='linear' else .003,weight_decay=.05)
    beats = []
    for step in range(UPDATES):
        j = index[step%len(index)]
        data = splits[j]
        p = torch.as_tensor(rng.integers(len(data.people),size=TRAIN_BATCH),device=device)
        q = torch.as_tensor(rng.choice(len(data.weights),size=TRAIN_BATCH,p=data.weights),device=device)
        f,spread,baseline = expansion(data,profiles[j],anchors[j],p,q)
        delta = model(f)
        loss = objective(baseline+spread*delta,data,q)+.09*delta.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        beats.append(loss.detach())
    if not torch.isfinite(torch.stack(beats)).all().item():
        raise FloatingPointError('Nonfinite retrieval calibration loss')
    return model.eval()


@torch.no_grad()
def learned_offset(data,profile,baseline,model):
    pieces = []
    n = baseline.shape[1]
    q = torch.arange(n,device=baseline.device)
    for p in range(len(data.people)):
        ids = torch.full_like(q,p)
        x,spread,_ = expansion(data,profile,baseline,ids,q)
        pieces.append(spread*model(x))
    return torch.stack(pieces)


def learn_and_select(splits,profiles,anchors):
    base = np.mean([d.measure(x).mean(0) for d,x in zip(splits,anchors,strict=True)],axis=0)
    choices = {('linear',0.):base}
    for kind in ('linear','nonlinear'):
        options = {weight:[] for weight in FRACTIONS}
        for outside,data in enumerate(splits):
            train = [i for i in range(len(splits)) if i!=outside]
            head = fit(splits,profiles,anchors,train,kind)
            delta = learned_offset(data,profiles[outside],anchors[outside],head)
            for weight in FRACTIONS:
                options[weight].append(data.measure(anchors[outside]+weight*delta).mean(0))
        choices.update({(kind,w):np.mean(score,axis=0) for w,score in options.items()})
    best = max(choices,key=lambda k:round(float(choices[k].mean()),9))
    model = fit(splits,profiles,anchors,list(range(len(splits))),best[0]) if best[1] else None
    return best,choices[best].tolist(),model


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            known = read_json(REFINEMENT/held/'comparison.json')
            cache = read_json(REFINEMENT/held/'cache.json')
            source = cache['protocol']['source']['source']
            previous = known['calibration']['single']
            base = Configuration(mixture=tuple(previous['mixture']),reference=previous['reference'],
                                 strength=previous['strength'])
            roster = source['participants']
            references = [roster.index(p) for p in source['validation_people']]
            pool = Rule(**source['pooling'])
            protocol = {'previous':known['protocol'],'base':previous,'cache':cache['cache_sha256'],
                        'code':sha(Path(__file__)),'references':references,'seed':SEED,'updates':UPDATES}
            folder = OUT/held
            folder.mkdir(exist_ok=True)
            path = folder/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: prior calibration protocol differs')
                continue
            if any(sha(Path(file))!=cache['cache_sha256'][part] for part,file in cache['files'].items()):
                raise ValueError(f'{held}: score cache differs from previous experiment')
            valid = [CalibrationData(p,device,pool) for key,p in cache['files'].items() if key!='test']
            shared = [d.shared(references) for d in valid]
            anchors = [d.combine(base) for d in valid]
            grid,validation = choose_grid(valid,shared,base)
            learned,validation['learned'],head = learn_and_select(valid,shared,anchors)
            validation['baseline'] = np.mean([d.measure(r).mean(0) for d,r in zip(valid,anchors,strict=True)],axis=0).tolist()
            choose = max(('baseline',*FAMILIES),key=lambda key:round(float(np.mean(validation[key])),9))
            print(f'{held}: validation { {k:[round(100*x,3) for x in q] for k,q in validation.items()} }; '
                  f'chose {choose}, learned {learned}',flush=True)
            del valid,shared,anchors
            clear_device_cache()
            test = CalibrationData(cache['files']['test'],device,pool)
            collective = test.shared(references)
            anchor = test.combine(base)
            results = {'baseline':test.measure(anchor,extras=True)}
            expected = np.array([[known['test']['single'][roster[p]][k] for k in METRICS] for p in test.people])
            if not np.allclose(expected,results['baseline'],atol=1e-6,rtol=0):
                raise ValueError(f'{held}: strongest single-window score did not reproduce')
            for name,rule in grid.items():
                results[name] = test.measure(corrected(test,collective,rule),test.with_pooling(rule),extras=True)
            tuned = anchor+learned[1]*learned_offset(test,collective,anchor,head) if head is not None else anchor
            results['learned'] = test.measure(tuned,extras=True)
            results['selected'] = results[choose]
            state_ref = None
            if head is not None:
                file = folder/'learned.pt'
                save_checkpoint(file,{'weights':cpu_weights(head),'settings':learned,'protocol':protocol})
                state_ref = sha(file)
            mapped = {name:{roster[i]:dict(zip(METRICS,map(float,row),strict=True))
                            for i,row in zip(test.people,data,strict=True)} for name,data in results.items()}
            publish_json(path,{'protocol':protocol,'calibration':{k:asdict(v) for k,v in grid.items()},
                               'learned':{'choice':learned,'weights_sha256':state_ref},'selected':choose,
                               'validation':validation,'test':mapped,'test_windows':len(test.truth)})
            print(f'{held}: test', {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in results.items()},flush=True)
            del test,collective,anchor,tuned,head
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
