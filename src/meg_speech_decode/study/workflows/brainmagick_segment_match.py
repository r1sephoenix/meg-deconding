"""Learn local and contextual audio matching on top of the strongest BrainMagick."""

from study_paths import clear_device_cache

import argparse
from copy import deepcopy
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_calibration import CalibrationData
from brainmagick_calibration_transfer import restore
from brainmagick_compact_phonetics import EvaluationBank, compact
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, standard
from brainmagick_mps import BATCH, PRE, RATE, ROOT, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import load_current
from brainmagick_retrieval_refinement import METRICS, OUT as REFINEMENT
from brainmagick_wordrank_tuning import LateCheck, LateLayers, TrainingBank, early, late, mix_scores
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_segment_match'
MANIFEST = ROOT/'brainmagick_architecture_selection'/'selected_models.json'
SEED = 281146
EPOCHS, STEPS, TRAIN_BATCH = 6, 40, 16
BLOCK, WIDTH = 6, 48
EDGES = (2,10,18,26,42,54)
PRIORS = (.08,.34,.28,.22,.08)
LAGS = {'fixed':(0,), 'flexible':(-2,-1,0,1,2)}
WEIGHTS = (.025,.05,.10,.20,.35,.50)
TRAIN_WEIGHT = .35


def tokens(frames):
    return frames.unflatten(1,(-1,BLOCK)).mean(2)


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128,WIDTH,bias=False)
        self.local = nn.Conv1d(WIDTH,WIDTH,3,padding=1,groups=WIDTH,bias=False)
        with torch.no_grad():
            self.linear.weight.mul_(.12)
            self.linear.weight[:,:WIDTH].add_(torch.eye(WIDTH))
            self.local.weight.zero_()

    def forward(self,x):
        z = self.linear(x)
        sequence = z.reshape(-1,z.shape[-2],WIDTH)
        filtered = self.local(sequence.transpose(1,2)).transpose(1,2).reshape_as(z)
        return F.normalize(z+filtered,dim=-1)


class SegmentMatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.meg,self.audio = Projection(),Projection()
        self.audio.load_state_dict(self.meg.state_dict())
        self.gate = nn.Linear(WIDTH,1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.register_buffer('prior',torch.tensor(PRIORS).log())
        length = EDGES[-1]-EDGES[0]
        windows = torch.zeros(length,len(EDGES)-1)
        for j,(lo,hi) in enumerate(zip(EDGES[:-1],EDGES[1:],strict=True)):
            windows[lo-EDGES[0]:hi-EDGES[0],j] = 1/(hi-lo)
        self.register_buffer('windows',windows)

    def compare(self,brain,sound,lags):
        lo,hi = EDGES[0],EDGES[-1]
        brain = self.meg(brain)[:,lo:hi]
        pooled = (brain.transpose(1,2) @ self.windows).transpose(1,2)
        gate = (self.gate(pooled).squeeze(-1)+self.prior).softmax(-1)
        similarity = []
        for d in lags:
            if sound.ndim==4:
                local = torch.einsum('btd,bctd->bct',brain,sound[:,:,lo+d:hi+d])
            else:
                local = torch.einsum('btd,ctd->bct',brain,sound[:,lo+d:hi+d])
            similarity.append(local @ self.windows)
        if len(lags)==1:
            per_window = similarity[0]
        else:
            probabilities = brain.new_tensor([-(d/1.15)**2/2 for d in lags]).log_softmax(0)
            temperature = .075
            per_window = temperature*(torch.stack(similarity)/temperature+
                                      probabilities[:,None,None,None]).logsumexp(0)
        return (per_window*gate[:,None]).sum(-1),gate


def audio_tokens(fold,rows,mean,basis):
    return torch.cat([tokens(compact(fold.y(rows[i:i+BATCH]),mean,basis))
                      for i in range(0,len(rows),BATCH)])


class TrainingSplit:
    def __init__(self,fold,entries,mean,basis):
        self.ranking = TrainingBank(fold,entries,mean,basis)
        self.audio = audio_tokens(fold,self.ranking.rows,mean,basis)


class ValidationSplit:
    def __init__(self,fold,rows,metadata,path,config,parent,head,mean,basis,alpha,weight,pool,tail):
        baseline = config['base']
        rule = restore(baseline['calibration'])
        self.data = CalibrationData(path,fold.device,pool)
        bank = EvaluationBank(fold,rows,metadata,mean,basis,alpha,pool)
        anchor = LateCheck(fold,parent,head,weight,bank,self.data,rule,baseline['reference_listeners'],False)
        sound = audio_tokens(fold,bank.rows,mean,basis)
        self.audio = sound[anchor.index]
        self.pool = anchor.pool
        self.table = anchor.anchor
        self.brain = []
        with torch.no_grad():
            for j,p in enumerate(self.data.people):
                hidden = anchor.capture(p)
                if tail is not None:
                    diff = (anchor.score(hidden,tail)-self.data.current[j])*anchor.factor[j]
                    self.table[j] += config['weight']*diff
                z = [tokens(compact(late(parent,h,tail),mean,basis)) for h in hidden]
                self.brain.append(torch.cat(z))

    def measure(self,update=0.,weight=0.,extras=False):
        z = self.table+weight*update
        return self.data.measure(z,self.pool,extras)

    @torch.no_grad()
    def score(self,net,lags,shifted=False):
        changed,gates = [],[]
        bank = net.audio(self.audio)
        for brain in self.brain:
            if shifted:
                brain = brain.roll(len(brain)//2,dims=0)
            rows = [net.compare(part,bank,lags) for part in brain.split(BATCH)]
            score,gate = (torch.cat(arrays) for arrays in zip(*rows,strict=True))
            changed.append(standard(score))
            gates.append(gate.mean(0))
        return torch.stack(changed)*self.data.spread,torch.stack(gates).mean(0).cpu().tolist()


def train_epoch(fold,parent,head,tail,training,models,optimizers,mean,basis,alpha,weight,rng):
    losses = {k:[] for k in models}
    for i in range(STEPS):
        split = training[i%len(training)]
        bank = split.ranking
        ids = rng.choice(len(bank.rows),TRAIN_BATCH,replace=False)
        rows = [bank.rows[j] for j in ids]
        listeners = rng.integers(len(fold.inputs.roster),size=len(rows))
        with torch.no_grad():
            people = torch.as_tensor(listeners,device=fold.device)
            y = late(parent,early(parent,fold.x(rows,listeners),people),tail)
            q = compact(y,mean,basis)
            broad = y.flatten(1)@bank.wide.T
            direct = q.flatten(1)@bank.audio.T
            updated = head(q).flatten(1)@bank.audio.T
            anchor = mix_scores(broad,direct,updated,alpha,weight)
            selected = torch.as_tensor(np.stack([bank.shortlist(x,j,rng)[0]
                                                 for x,j in zip(anchor.cpu().numpy(),ids,strict=True)]),
                                       device=fold.device)
            base = standard(anchor.gather(1,selected))
            audio = split.audio[selected]
            neural = tokens(q)
        target = torch.zeros(len(rows),device=fold.device,dtype=torch.long)
        for name,model in models.items():
            score,_ = model.compare(neural,model.audio(audio),LAGS[name])
            prediction = base+TRAIN_WEIGHT*standard(score)
            loss = F.cross_entropy(prediction/.65,target)
            optimizers[name].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizers[name].step()
            losses[name].append(loss.detach())
    means = {name:torch.stack(series).mean().item() for name,series in losses.items()}
    if not np.isfinite(list(means.values())).all():
        raise FloatingPointError('Nonfinite segment matching loss')
    return means


def metric(x):
    return round(float(np.mean(x[:2])),9)


def validation(models,splits):
    values = {}
    for name,model in models.items():
        deltas = [split.score(model,LAGS[name])[0] for split in splits]
        values[name] = [{'weight':w,'validation':np.mean([
            split.measure(d,w).mean(0) for split,d in zip(splits,deltas,strict=True)],axis=0).tolist()}
                        for w in WEIGHTS]
    return values


def fit(fold,parent,head,tail,training,valid,mean,basis,alpha,weight,work,protocol):
    torch.manual_seed(SEED)
    original = SegmentMatch().to(fold.device)
    models = {name:deepcopy(original) for name in LAGS}
    optimizers = {name:torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=.008)
                  for name,net in models.items()}
    baseline = np.mean([s.measure().mean(0) for s in valid],axis=0).tolist()
    picked = {name:{'epoch':0,'weight':0.,'validation':baseline} for name in models}
    history = []
    rng = np.random.default_rng(SEED)
    for n in range(1,EPOCHS+1):
        loss = train_epoch(fold,parent,head,tail,training,models,optimizers,mean,basis,alpha,weight,rng)
        record = {'epoch':n,'training':loss}
        if n%2==0:
            record['grid'] = validation(models,valid)
            for name,grid in record['grid'].items():
                option = max(grid,key=lambda x:metric(x['validation']))
                if metric(option['validation'])>metric(picked[name]['validation']):
                    path = work/f'{name}.pt'
                    save_checkpoint(path,{'model':cpu_weights(models[name]),'settings':option,'protocol':protocol})
                    picked[name] = {**option,'epoch':n,'sha256':sha(path)}
        history.append(record)
        publish_json(work/'validation.json',{'baseline':baseline,'epochs':history,'selected':picked})
        print(f'{fold.held}: epoch {n}, losses {loss}, '
              f'selected { {k:(v["epoch"],v["weight"]) for k,v in picked.items()} }',flush=True)
    return picked,baseline


def controlled_scores(fold,test,picks,work,protocol):
    values = {'baseline':test.measure(extras=True)}
    diagnostics = {}
    for name,chosen in picks.items():
        if not chosen['weight']:
            values[name] = values['baseline']
            continue
        checkpoint = work/f'{name}.pt'
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if sha(checkpoint)!=chosen['sha256'] or saved['protocol']!=protocol:
            raise ValueError(f'{fold.held}/{name}: segment matching checkpoint changed')
        net = SegmentMatch().to(fold.device).eval()
        net.load_state_dict(saved['model'])
        delta,gates = test.score(net,LAGS[name])
        values[name] = test.measure(delta,chosen['weight'],extras=True)
        displaced = test.score(net,LAGS[name],shifted=True)[0]
        diagnostics[name] = {
            'window_weights':gates,
            'shifted_update':test.measure(displaced,chosen['weight'],extras=True).mean(0).tolist(),
        }
    return values,diagnostics


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotation,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    forms = {(s,t):w for pile in trials.values() for s,t,w in pile}
    manifest = read_json(MANIFEST)['late_audio']
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            config = manifest[held]
            prior = read_json(Path(config['report']))
            reference = read_json(Path(config['base']['report']))
            cache = read_json(REFINEMENT/held/'cache.json')
            source = cache['protocol']['source']['source']
            if (source['annotations']!=annotation or source['phone_files']!=phones
                    or reference['protocol']['cache']!=cache['cache_sha256']
                    or config['validation']!=prior['selected']['audio']['validation']):
                raise ValueError(f'{held}: evaluation sources changed')
            protocol = {'original':reference['protocol'],'control':config,'code':sha(Path(__file__)),
                        'seed':SEED,'epochs':EPOCHS,'steps':STEPS,'lags':{k:list(v) for k,v in LAGS.items()},
                        'regions_ms':[1000*(e*BLOCK-PRE)/RATE for e in EDGES]}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: existing segment results use a different protocol')
                continue
            if any(sha(Path(p))!=cache['cache_sha256'][k] for k,p in cache['files'].items()):
                raise ValueError(f'{held}: cached evaluation scores changed')
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            parent,head,mean,basis,alpha,weight,pool,_,_ = load_current(fold)
            tail = None
            if config['weight']:
                file = Path(config['checkpoint'])
                if sha(file)!=config['sha256']:
                    raise ValueError(f'{held}: control checkpoint changed')
                tail = LateLayers(parent.core).to(device).eval().requires_grad_(False)
                tail.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['state'])

            def prepare(mode,rows):
                return ValidationSplit(fold,rows,metadata,cache['files'][mode],config,
                                       parent,head,mean,basis,alpha,weight,pool,tail)

            print(f'{held}: preparing the matched training and validation banks',flush=True)
            training = [TrainingSplit(fold,[(s,j,forms[s,j]) for s,j in fold.train if s==story],mean,basis)
                        for story in fold.split_counts]
            valid = [prepare(story,[(s,j,forms[s,j]) for s,j in fold.validation if s==story])
                     for story in fold.split_counts]
            picked,baseline = fit(fold,parent,head,tail,training,valid,mean,basis,alpha,weight,work,protocol)
            if not np.allclose(baseline,config['validation'],atol=1e-6,rtol=0.):
                raise ValueError(f'{held}: the validation accuracy of the previous best model changed')
            del training,valid
            clear_device_cache()
            print(f'{held}: evaluating on the held-out story',flush=True)
            test = prepare('test',fold.test)
            onsets = np.array([onset for _,onset,_ in fold.test])
            if np.min(abs(onsets-np.roll(onsets,len(onsets)//2)))<RATE*30:
                raise ValueError(f'{held}: displaced control windows remain close to their original times')
            values,diagnostics = controlled_scores(fold,test,picked,work,protocol)
            known = np.array([[prior['test']['audio'][inputs.roster[i]][k] for k in METRICS]
                              for i in test.data.people])
            if not np.allclose(known,values['baseline'],rtol=0.,atol=1e-6):
                raise ValueError(f'{held}: the prior test accuracy did not reproduce')
            mapped = {k:{inputs.roster[i]:dict(zip(METRICS,map(float,v),strict=True))
                         for i,v in zip(test.data.people,rows,strict=True)}
                      for k,rows in values.items()}
            chosen = max(('baseline',*LAGS),
                         key=lambda k:metric(baseline if k=='baseline' else picked[k]['validation']))
            publish_json(path,{'protocol':protocol,'test':mapped,'selected':picked,'architecture':chosen,
                               'validation_baseline':baseline,'windows':len(fold.test),'diagnostics':diagnostics})
            print(f'{held}: {chosen}, test '
                  f'{ {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in values.items()} }',flush=True)
            del test,parent,head,tail
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=BIRCH_TRAIN,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
