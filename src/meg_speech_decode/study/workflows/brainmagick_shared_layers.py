"""Train an early BrainMagick block with a shared latent target from other listeners."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_calibration import CalibrationData, OUT as CALIBRATION, corrected
from brainmagick_calibration_transfer import restore
from brainmagick_compact_phonetics import EvaluationBank, LOCAL, TrainingAudio, compact
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, standard
from brainmagick_listener_teacher import candidate_scores
from brainmagick_mps import BATCH, ROOT, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import load_current
from brainmagick_retrieval_refinement import METRICS, OUT as REFINEMENT
from brainmagick_spacetime import inputs_for
from brainmagick_temporal_adapter import TemporalAdapter
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_shared_layers'
SEED, EPOCHS, STEPS, TRAIN_BATCH = 281139, 6, 36, 16
AFTER, POOL_SIZE, DONORS, FRAMES, DIMENSIONS = 4, 8, 4, 24, 64
LR, AGREEMENT = 2e-4, .25
MODES = ('audio','shared')
FRACTIONS = (.2,.5,1.)


def blocks(net,signal,first,last):
    for i in range(first,last):
        filtered = net.layers[i](signal)
        signal = filtered+signal if filtered.shape==signal.shape else filtered
        if str(i) in net.gates:
            signal = net.gates[str(i)](signal)
    return signal


@torch.no_grad()
def stem(model,x,person):
    net = model.core
    virtual = net.stem((net.merge@net.basis.T).softmax(1)@x)
    common = net.shared_subject@virtual
    specific = torch.bmm(net.left_subject[person],torch.bmm(net.right_subject[person],virtual))
    return blocks(net,common+specific,0,AFTER)


def output(model,x):
    state = blocks(model.core,x,AFTER,len(model.core.layers))
    if model.original is not None:
        state = model.original(state)
    return model.core.output(state)


@torch.no_grad()
def consensus(fold,parent,training,people,frames):
    points = []
    for p in people:
        selections = []
        for j in range(0,len(training.rows),BATCH):
            rows = np.arange(j,min(j+BATCH,len(training.rows)))
            indexes = np.full(len(rows),p,dtype=np.int64)
            features = stem(parent,*inputs_for(fold,training,rows,indexes))
            selections.append(features.index_select(-1,frames).transpose(1,2).cpu().half())
        points.append(torch.cat(selections))
    sample = np.random.default_rng(SEED).choice(len(training.rows),min(320,len(training.rows)),replace=False)
    averaged = torch.stack([p[sample].float() for p in points]).mean(0).flatten(0,1)
    center = averaged.mean(0)
    averaged = averaged-center
    _,vectors = torch.linalg.eigh(averaged.T@averaged/len(averaged))
    basis = vectors[:,-DIMENSIONS:].contiguous()
    targets = torch.stack([(p.float()-center)@basis for p in points])
    variability = targets.mean(0).flatten(0,1).std(0).clamp_min(.01)
    return basis.to(fold.device),center.to(fold.device),variability.to(fold.device),targets.numpy()


def train_epoch(fold,parent,readout,blend,training,models,optimizers,target,people,params,frames,rng):
    basis,mean,scale = params
    costs = {name:[] for name in models}
    for _ in range(STEPS):
        rows = rng.choice(len(training.rows),TRAIN_BATCH,replace=False)
        listener = rng.integers(len(fold.inputs.roster),size=len(rows))
        source = stem(parent,*inputs_for(fold,training,rows,listener))
        own = np.stack([rng.choice(np.flatnonzero(people!=p),DONORS,replace=False) for p in listener])
        guide = torch.as_tensor(target[own,rows[:,None]].mean(1),device=fold.device)
        chosen = np.column_stack((rows,training.alternatives(rows,rng)['phonetic']))
        truth = torch.zeros(len(rows),device=fold.device,dtype=torch.long)
        for name,module in models.items():
            changed = module(source)
            acoustic = output(parent,changed)
            raw = compact(acoustic,training.mean,training.basis)
            projected = raw+blend*(readout(raw)-raw)
            wide,local = candidate_scores(training,projected,chosen)
            error = .65*F.cross_entropy(wide,truth)+.35*F.cross_entropy(local,truth)
            adjustment = changed-source
            error = error+.025*adjustment.square().mean()
            if name=='shared':
                observations = (changed.index_select(-1,frames).transpose(1,2)-mean)@basis
                error = error+AGREEMENT*F.smooth_l1_loss(observations/scale,guide/scale)
            optimizers[name].zero_grad(set_to_none=True)
            error.backward()
            optimizers[name].step()
            costs[name].append(error.detach())
    report = {k:torch.stack(values).mean().item() for k,values in costs.items()}
    if not np.isfinite(list(report.values())).all():
        raise FloatingPointError('A loss diverged in early-layer learning')
    return report


class CalibrationCheck:
    def __init__(self,fold,parent,head,weight,bank,data,rule,ref,retain):
        self.fold,self.parent,self.head,self.weight = fold,parent,head,weight
        self.bank,self.data = bank,data
        profile = data.shared(ref)
        self.anchor = corrected(data,profile,rule)
        self.pool = data.with_pooling(rule)
        background = rule.personal*data.bg+(1.-rule.personal)*profile
        self.factor = (1.-sum(rule.mixture))*(-rule.variance*background[:,2,None,:]).clamp(-1.,1.).exp()
        self.index = data.truth.argsort()
        self.latent = [self.capture(p) for p in data.people] if retain else None
        probe = self.score(self.latent[0] if retain else self.capture(data.people[0]),None)
        if not torch.allclose(probe,self.data.current[0],atol=.0005,rtol=3e-5):
            raise ValueError(f'{fold.held}: split prefix and suffix differ from current BrainMagick')

    @torch.no_grad()
    def capture(self,person):
        portions = []
        for j in range(0,len(self.bank.rows),BATCH):
            rows = np.arange(j,min(j+BATCH,len(self.bank.rows)))
            listener = np.full(len(rows),person,dtype=np.int64)
            portions.append(stem(self.parent,*inputs_for(self.fold,self.bank,rows,listener)))
        return portions

    @torch.no_grad()
    def score(self,latents,adapter):
        base,low,add = [],[],[]
        for x in latents:
            intermediate = x if adapter is None else adapter(x)
            sound = output(self.parent,intermediate)
            representation = compact(sound,self.bank.mean,self.bank.basis)
            base.append((sound.flatten(1)@self.bank.audio.T)[:,self.index])
            low.append((representation.flatten(1)@self.bank.compact_audio.T)[:,self.index])
            if self.weight:
                updated = self.head(representation)
                add.append((updated.flatten(1)@self.bank.compact_audio.T)[:,self.index])
        z = torch.cat(base)
        a = self.bank.alpha
        spread = z.std(1,keepdim=True)
        mean = z.mean(1,keepdim=True)
        fixed = standard(torch.cat(low))
        z = (1.-a)*z+a*(mean+spread*fixed)
        return z+self.weight*a*spread*(standard(torch.cat(add))-fixed) if add else z

    def delta(self,model):
        result = []
        for j,p in enumerate(self.data.people):
            hidden = self.latent[j] if self.latent is not None else self.capture(p)
            result.append((self.score(hidden,model)-self.data.current[j])*self.factor[j])
        return torch.stack(result)

    def evaluate(self,delta=0.,extras=False):
        return self.data.measure(self.anchor+delta,self.pool,extras=extras)


def fit(fold,parent,head,weight,training,checks,projected,teachers,frames,parameters,work,protocol):
    torch.manual_seed(SEED)
    networks = {mode:TemporalAdapter((1,6)).to(fold.device) for mode in MODES}
    networks['shared'].load_state_dict(networks['audio'].state_dict())
    optimizers = {name:torch.optim.AdamW(net.parameters(),lr=LR) for name,net in networks.items()}
    baseline = np.mean([x.evaluate().mean(0) for x in checks],axis=0)
    picked = {name:{'epoch':0,'weight':0.,'validation':baseline.tolist()} for name in MODES}
    history = []
    rng = np.random.default_rng(SEED)
    for i in range(1,EPOCHS+1):
        value = train_epoch(fold,parent,head,weight,training,networks,optimizers,projected,teachers,
                            parameters,frames,rng)
        entry = {'epoch':i,'loss':value}
        if i%2==0:
            for name,model in networks.items():
                updates = [s.delta(model) for s in checks]
                comparison = {a:np.mean([s.evaluate(delta*a).mean(0)
                                         for s,delta in zip(checks,updates,strict=True)],axis=0)
                              for a in FRACTIONS}
                choice = max(FRACTIONS,key=lambda a:round(float(comparison[a].mean()),9))
                if comparison[choice].mean()>np.mean(picked[name]['validation'])+1e-8:
                    file = work/f'{name}.pt'
                    save_checkpoint(file,{'adapter':cpu_weights(model),'epoch':i,'protocol':protocol})
                    picked[name] = {'epoch':i,'weight':choice,'validation':comparison[choice].tolist(),'sha256':sha(file)}
                entry[name] = {str(a):quality.tolist() for a,quality in comparison.items()}
        history.append(entry)
        print(f'{fold.held}: shared layer epoch {i}',value,{k:(v['epoch'],v['weight']) for k,v in picked.items()},
              flush=True)
        publish_json(work/'validation.json',{'baseline':baseline.tolist(),'epochs':history,'selected':picked})
    return picked


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotation,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    forms = {(s,t):w for rows in trials.values() for s,t,w in rows}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            current = read_json(CALIBRATION/held/'comparison.json')
            base = read_json(REFINEMENT/held/'cache.json')
            src = base['protocol']['source']['source']
            if (src['annotations']!=annotation or src['phone_files']!=phones
                    or current['protocol']['cache']!=base['cache_sha256']):
                raise ValueError(f'{held}: data and frozen scores disagree')
            refs = current['protocol']['references']
            rule = restore(current['calibration'][current['selected']])
            protocol = {'previous':current['protocol'],'code':sha(Path(__file__)),'seed':SEED,'after':AFTER,
                        'epoch_count':EPOCHS,'steps':STEPS,'teacher_pool':POOL_SIZE,'donors':DONORS,
                        'common_dimensions':DIMENSIONS,'weight':AGREEMENT}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: prior shared-layer experiment differs')
                continue
            if any(sha(Path(p))!=base['cache_sha256'][key] for key,p in base['files'].items()):
                raise ValueError(f'{held}: input cache differs')
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            parent,head,mean,basis,alpha,weight,pool,_,_ = load_current(fold)
            training = TrainingAudio(fold,[(s,t,forms[s,t]) for s,t in fold.train],metadata,mean,basis)
            teacher = np.random.default_rng(SEED).choice(len(inputs.roster),POOL_SIZE,replace=False)
            frames = torch.as_tensor(np.rint(np.linspace(LOCAL.start,LOCAL.stop-1,FRAMES)).astype(int),device=device)
            print(f'{held}: computing shared early activity from training stories',flush=True)
            guide,center,scale,projected = consensus(fold,parent,training,teacher,frames)

            def check(key,entries,retain):
                data = CalibrationData(base['files'][key],device,pool)
                bank = EvaluationBank(fold,entries,metadata,mean,basis,alpha,pool)
                return CalibrationCheck(fold,parent,head,weight,bank,data,rule,refs,retain)

            validation = [check(s,[(a,t,forms[a,t]) for a,t in fold.validation if a==s],True)
                          for s in fold.split_counts]
            picked = fit(fold,parent,head,weight,training,validation,projected,teacher,frames,
                         (guide,center,scale),work,protocol)
            initial = np.mean([x.evaluate().mean(0) for x in validation],axis=0).tolist()
            del validation,training,projected,guide
            clear_device_cache()
            test = check('test',fold.test,False)
            values = {'baseline':test.evaluate(extras=True)}
            models = {}
            for name,spec in picked.items():
                if spec['epoch']:
                    file = work/f'{name}.pt'
                    if sha(file)!=spec['sha256']:
                        raise ValueError(f'{held}: modified adapter weights before test')
                    model = TemporalAdapter((1,6)).to(device).eval()
                    model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['adapter'])
                    models[name] = model
            updates = {k:[] for k in models}
            for j,p in enumerate(test.data.people):
                hidden = test.capture(p) if models else None
                for name,model in models.items():
                    updates[name].append((test.score(hidden,model)-test.data.current[j])*test.factor[j])
            for name in MODES:
                values[name] = (test.evaluate(torch.stack(updates[name])*picked[name]['weight'],extras=True)
                                if name in models else values['baseline'])
            expected = np.array([[current['test']['selected'][inputs.roster[p]][k] for k in METRICS]
                                 for p in test.data.people])
            if not np.allclose(expected,values['baseline'],atol=1e-6,rtol=0):
                raise ValueError(f'{held}: current model did not reproduce')
            result = {k:{inputs.roster[i]:dict(zip(METRICS,map(float,p),strict=True))
                         for i,p in zip(test.data.people,v,strict=True)} for k,v in values.items()}
            publish_json(path,{'protocol':protocol,'test':result,'selected':picked,
                               'initial_validation':initial,'teacher_ids':teacher.tolist(),
                               'test_windows':len(test.data.truth)})
            print(f'{held}: early layer test',{k:(100*v.mean(0)[:2]).round(3).tolist()
                                              for k,v in values.items()},flush=True)
            del test,parent,head,models,updates
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
