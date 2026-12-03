"""Tune existing late BrainMagick layers on the errors of the current model."""

from study_paths import clear_device_cache

import argparse
from copy import deepcopy
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_calibration import CalibrationData, OUT as CALIBRATION
from brainmagick_calibration_transfer import restore
from brainmagick_compact_phonetics import EvaluationBank, compact
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, standard
from brainmagick_mps import BATCH, ROOT, WIN, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import load_current
from brainmagick_retrieval_refinement import METRICS, OUT as REFINEMENT
from brainmagick_shared_layers import CalibrationCheck, blocks, stem
from brainmagick_word_finetune import bank_for
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_wordrank_tuning'
SEED, EPOCHS, STEPS, TRAIN_BATCH = 281140, 4, 38, 16
LR, HARD, RANDOM, EXTRA_POSITIVE = 1.5e-5, 20, 24, 4
FRACTIONS = (.2,.5,1.)
MODES = ('audio','word')
DEPTH = 8


class LateLayers(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.layers = deepcopy(net.layers[DEPTH:])
        self.gate = deepcopy(net.gates['9'])
        self.requires_grad_(True).eval()

    def forward(self,x):
        for layer in self.layers:
            x = x+layer(x)
        return self.gate(x)


@torch.no_grad()
def early(parent,signal,people):
    return blocks(parent.core,stem(parent,signal,people),4,DEPTH)


def late(parent,hidden,tail):
    z = blocks(parent.core,hidden,DEPTH,len(parent.core.layers)) if tail is None else tail(hidden)
    if parent.original is not None:
        z = parent.original(z)
    return parent.core.output(z)


class LateCheck(CalibrationCheck):
    @torch.no_grad()
    def capture(self,person):
        portions = []
        for i in range(0,len(self.bank.rows),BATCH):
            group = self.bank.rows[i:i+BATCH]
            p = np.full(len(group),person,dtype=np.int64)
            portions.append(early(self.parent,self.fold.x(group,p),torch.as_tensor(p,device=self.fold.device)))
        return portions

    @torch.no_grad()
    def score(self,latents,adapter):
        broad,low,adjusted = [],[],[]
        for state in latents:
            sound = late(self.parent,state,adapter)
            q = compact(sound,self.bank.mean,self.bank.basis)
            broad.append((sound.flatten(1)@self.bank.audio.T)[:,self.index])
            low.append((q.flatten(1)@self.bank.compact_audio.T)[:,self.index])
            adjusted.append((self.head(q).flatten(1)@self.bank.compact_audio.T)[:,self.index])
        return mix_scores(torch.cat(broad),torch.cat(low),torch.cat(adjusted),self.bank.alpha,self.weight)


def mix_scores(wide,low,learned,alpha,weight):
    mean,spread = wide.mean(1,keepdim=True),wide.std(1,keepdim=True)
    fixed = standard(low)
    score = (1-alpha)*wide+alpha*(mean+spread*fixed)
    return score+weight*alpha*spread*(standard(learned)-fixed)


class TrainingBank:
    def __init__(self,fold,entries,mean,basis):
        self.rows,self.labels,_,_,self.wide = bank_for(fold,entries)
        self.mean,self.basis = mean,basis
        compact_audio = []
        for i in range(0,len(entries),BATCH):
            audio = compact(fold.y(self.rows[i:i+BATCH]),mean,basis)
            compact_audio.append(F.normalize(audio.flatten(1),dim=1))
        self.audio = torch.cat(compact_audio)
        self.groups = self.labels.cpu().numpy()
        self.onsets = np.array([t for _,t in self.rows])

    def shortlist(self,guess,j,rng):
        allowed = abs(self.onsets-self.onsets[j])>=WIN
        same_word = self.groups==self.groups[j]
        negative = np.flatnonzero(allowed&~same_word)
        best = negative[np.argsort(guess[negative])[-HARD:]]
        alternatives = np.setdiff1d(negative,best)
        random = rng.choice(alternatives,RANDOM,replace=False)
        accepted = np.flatnonzero(allowed&same_word)
        supporting = rng.choice(accepted,min(len(accepted),EXTRA_POSITIVE),replace=False)
        selected = np.r_[j,best,random,supporting]
        if len(supporting)<EXTRA_POSITIVE:
            selected = np.r_[selected,rng.choice(np.setdiff1d(alternatives,random),
                                                 EXTRA_POSITIVE-len(supporting),replace=False)]
        _,inverse,counts = np.unique(self.groups[selected],return_inverse=True,return_counts=True)
        return selected,counts[inverse],self.groups[selected]==self.groups[j]


def epoch(fold,parent,head,alpha,weight,banks,pool,models,optimizers,rng):
    costs = {name:[] for name in models}
    for i in range(STEPS):
        bank = banks[i%len(banks)]
        ids = rng.choice(len(bank.rows),TRAIN_BATCH,replace=False)
        rows = [bank.rows[j] for j in ids]
        p = rng.integers(len(fold.inputs.roster),size=len(rows))
        state = early(parent,fold.x(rows,p),torch.as_tensor(p,device=fold.device))
        with torch.no_grad():
            frozen = late(parent,state,None)
            predicted = head(compact(frozen,bank.mean,bank.basis))
            guess = (predicted.flatten(1)@bank.audio.T).cpu().numpy()
        order = [bank.shortlist(x,j,rng) for x,j in zip(guess,ids,strict=True)]
        indices,counts,positives = [np.stack(item) for item in zip(*order,strict=True)]
        candidates,location = np.unique(indices,return_inverse=True)
        columns = torch.as_tensor(candidates,device=fold.device)
        selected = torch.as_tensor(location.reshape(indices.shape),device=fold.device)
        counts = torch.as_tensor(counts,dtype=torch.float32,device=fold.device).log()
        positives = torch.as_tensor(positives,device=fold.device)
        answer = torch.zeros(TRAIN_BATCH,device=fold.device,dtype=torch.long)
        audio_wide,audio_low = bank.wide[columns],bank.audio[columns]
        for name,model in models.items():
            sound = late(parent,state,model)
            q = compact(sound,bank.mean,bank.basis)
            broad = (sound.flatten(1)@audio_wide.T).gather(1,selected)
            low = (q.flatten(1)@audio_low.T).gather(1,selected)
            learned = (head(q).flatten(1)@audio_low.T).gather(1,selected)
            ranked = mix_scores(broad,low,learned,alpha,weight)
            acoustic = F.cross_entropy(ranked/pool.temperature,answer)
            if name=='word':
                word = ranked/pool.temperature-pool.count*counts
                grouped = (word.logsumexp(1)-word.masked_fill(~positives,-torch.inf).logsumexp(1)).mean()
                acoustic = .35*acoustic+.65*grouped
            loss = acoustic+.1*F.mse_loss(compact(sound,bank.mean,bank.basis),compact(frozen,bank.mean,bank.basis))
            optimizers[name].zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizers[name].step()
            costs[name].append(loss.detach())
    values = {k:torch.stack(v).mean().item() for k,v in costs.items()}
    if not np.isfinite(list(values.values())).all():
        raise FloatingPointError('Nonfinite late-layer fine-tuning loss')
    return values


def fit(fold,parent,head,alpha,weight,banks,pool,checks,work,protocol):
    models = {name:LateLayers(parent.core).to(fold.device) for name in MODES}
    optimizers = {name:torch.optim.AdamW(net.parameters(),lr=LR) for name,net in models.items()}
    baseline = np.mean([d.evaluate().mean(0) for d in checks],axis=0)
    picked = {name:{'epoch':0,'weight':0.,'validation':baseline.tolist()} for name in MODES}
    history = []
    rng = np.random.default_rng(SEED)
    for n in range(1,EPOCHS+1):
        loss = epoch(fold,parent,head,alpha,weight,banks,pool,models,optimizers,rng)
        step = {'training':loss,'epoch':n}
        if n%2==0:
            for name,model in models.items():
                updates = [d.delta(model) for d in checks]
                values = {w:np.mean([d.evaluate(e*w).mean(0)
                                     for d,e in zip(checks,updates,strict=True)],axis=0) for w in FRACTIONS}
                chosen = max(values,key=lambda w:round(float(values[w].mean()),9))
                q = values[chosen]
                if q.mean()>np.mean(picked[name]['validation'])+1e-8:
                    path = work/f'{name}.pt'
                    save_checkpoint(path,{'state':cpu_weights(model),'protocol':protocol,'epoch':n})
                    picked[name] = {'epoch':n,'weight':chosen,'validation':q.tolist(),'sha256':sha(path)}
                step[name] = {str(w):a.tolist() for w,a in values.items()}
        history.append(step)
        print(f'{fold.held}: late layer epoch {n}',loss,{k:(v['epoch'],v['weight']) for k,v in picked.items()},flush=True)
        publish_json(work/'validation.json',{'baseline':baseline.tolist(),'history':history,'selected':picked})
    return picked,baseline.tolist()


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotation,phones = source_trials(inputs)
    meta = align_metadata(trials)
    forms = {(s,t):w for rows in trials.values() for s,t,w in rows}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            current = read_json(CALIBRATION/held/'comparison.json')
            old = read_json(REFINEMENT/held/'cache.json')
            src = old['protocol']['source']['source']
            if (src['annotations']!=annotation or src['phone_files']!=phones
                    or old['cache_sha256']!=current['protocol']['cache']):
                raise ValueError(f'{held}: mismatched source data')
            rule = restore(current['calibration'][current['selected']])
            references = current['protocol']['references']
            protocol = {'previous':current['protocol'],'code':sha(Path(__file__)),'depth':DEPTH,
                        'epochs':EPOCHS,'steps':STEPS,'hard':HARD,'random':RANDOM,'lr':LR,'seed':SEED}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: earlier end-to-end experiment differs')
                continue
            if any(sha(Path(p))!=old['cache_sha256'][key] for key,p in old['files'].items()):
                raise ValueError(f'{held}: fixed prior scores changed')
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            parent,head,mean,basis,alpha,weight,pool,_,_ = load_current(fold)
            banks = [TrainingBank(fold,[(r,t,forms[r,t]) for r,t in fold.train if r==s],mean,basis)
                     for s in fold.split_counts]

            def check(key,rows,retain):
                data = CalibrationData(old['files'][key],device,pool)
                bank = EvaluationBank(fold,rows,meta,mean,basis,alpha,pool)
                return LateCheck(fold,parent,head,weight,bank,data,rule,references,retain)

            checks = [check(s,[(r,t,forms[r,t]) for r,t in fold.validation if r==s],True)
                      for s in fold.split_counts]
            print(f'{held}: training the last two temporal layers',flush=True)
            selected,baseline = fit(fold,parent,head,alpha,weight,banks,checks[0].pool,checks,work,protocol)
            del checks,banks
            clear_device_cache()
            test = check('test',fold.test,False)
            values = {'baseline':test.evaluate(extras=True)}
            models = {}
            for name,v in selected.items():
                if v['epoch']:
                    file = work/f'{name}.pt'
                    if sha(file)!=v['sha256']:
                        raise ValueError(f'{held}: word rank checkpoint changed')
                    model = LateLayers(parent.core).to(device).eval()
                    model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['state'])
                    models[name] = model
            changes = {name:[] for name in models}
            for j,p in enumerate(test.data.people):
                hidden = test.capture(p) if models else None
                for name,model in models.items():
                    changes[name].append((test.score(hidden,model)-test.data.current[j])*test.factor[j])
            for name in MODES:
                values[name] = (test.evaluate(torch.stack(changes[name])*selected[name]['weight'],extras=True)
                                if name in models else values['baseline'])
            known = np.array([[current['test']['selected'][inputs.roster[i]][k] for k in METRICS]
                              for i in test.data.people])
            if not np.allclose(known,values['baseline'],rtol=0.,atol=1e-6):
                raise ValueError(f'{held}: strongest reference did not reproduce')
            mapped = {k:{inputs.roster[i]:dict(zip(METRICS,map(float,v),strict=True))
                         for i,v in zip(test.data.people,data,strict=True)} for k,data in values.items()}
            publish_json(path,{'protocol':protocol,'test':mapped,'selected':selected,
                               'initial_validation':baseline,'test_windows':len(test.data.truth)})
            print(f'{held}: late-layer test',{k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in values.items()},
                  flush=True)
            del test,models,changes,parent,head
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
