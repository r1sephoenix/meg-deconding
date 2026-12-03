"""Train a single-window readout using agreement among other listeners."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_acoustic_reweight import OUT as SPECTRAL, WeightedBank, spectral_weights
from brainmagick_calibration import CalibrationData, OUT as CALIBRATION, corrected
from brainmagick_calibration_transfer import OUT as TRANSFER, restore
from brainmagick_compact_phonetics import CompactReadout, TrainingAudio, LOCAL, METRICS, compact
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, standard
from brainmagick_mps import BATCH, ROOT, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import load_current
from brainmagick_retrieval_refinement import OUT as REFINEMENT, balancing
from brainmagick_spacetime import inputs_for
from brainmagick_word_ranking import Rule
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_listener_teacher'
SEED, EPOCHS, STEPS, TRAIN_BATCH = 281136, 5, 42, 16
TEACHERS, TEACHER_POOL = 4, 8
LR, TEMPERATURE, SOFTEN = 5e-4, .09, 1.6
MIXES = (0.,.25,.5,1.)
MODES = ('supervised','teacher')


def candidate_scores(audio,features,bank_ids):
    columns, inverse = np.unique(bank_ids,return_inverse=True)
    candidates = torch.as_tensor(columns,device=features.device)
    ids = torch.as_tensor(inverse.reshape(bank_ids.shape),device=features.device)
    full = F.normalize(features.flatten(1),dim=1) @ audio.full[candidates].T
    view = features[:,LOCAL]
    numerator = view.flatten(1) @ audio.local[candidates].T
    denominator = (view.square().sum(-1) @ audio.mask[candidates].T).clamp_min(1e-8).sqrt()
    return full.gather(1,ids)/TEMPERATURE,(numerator/denominator).gather(1,ids)/TEMPERATURE


@torch.no_grad()
def compact_state(fold,parent,prior,bank,rows,people):
    audio = parent(*inputs_for(fold,bank,rows,people))
    start = compact(audio,bank.mean,bank.basis)
    return start+prior[1]*(prior[0](start)-start)


@torch.no_grad()
def targets_from_listeners(fold,parent,prior,bank,choices,teachers):
    targets = []
    for person in teachers:
        blocks = []
        for start in range(0,len(bank.rows),BATCH):
            rows = np.arange(start,min(start+BATCH,len(bank.rows)))
            listeners = np.full(len(rows),person,dtype=np.int64)
            state = compact_state(fold,parent,prior,bank,rows,listeners)
            a,b = candidate_scores(bank,state,choices[rows])
            blocks.append(torch.stack((a,b),dim=1).cpu().numpy())
        targets.append(np.concatenate(blocks))
    return np.stack(targets)


def epoch(fold,parent,prior,bank,choices,teacher_ids,teacher_scores,heads,opt,rng):
    collected = {name:[] for name in heads}
    for _ in range(STEPS):
        rows = rng.choice(len(bank.rows),TRAIN_BATCH,replace=False)
        people = rng.integers(len(fold.inputs.roster),size=len(rows))
        other = np.stack([rng.choice(np.flatnonzero(teacher_ids!=p),TEACHERS,replace=False) for p in people])
        average = teacher_scores[other,rows[:,None]].mean(1)
        guidance = torch.as_tensor(average,device=fold.device).softmax(dim=-1)
        start = compact_state(fold,parent,prior,bank,rows,people)
        labels = torch.zeros(len(rows),dtype=torch.long,device=fold.device)
        for name,net in heads.items():
            learned = net(start)
            whole,local = candidate_scores(bank,learned,choices[rows])
            supervised = .65*F.cross_entropy(whole,labels)+.35*F.cross_entropy(local,labels)
            if name=='teacher':
                scores = torch.stack((whole,local),dim=1)
                soft = (average/SOFTEN).astype(np.float32)
                guidance = torch.as_tensor(soft,device=fold.device).softmax(dim=-1)
                matching = F.kl_div((scores/SOFTEN).log_softmax(dim=-1),guidance,reduction='none').sum(-1)
                hint = (matching[:,0]*.65+matching[:,1]*.35).mean()*SOFTEN**2
                supervised = .45*supervised+.55*hint
            loss = supervised+.05*(learned-start).square().mean()
            opt[name].zero_grad(set_to_none=True)
            loss.backward()
            opt[name].step()
            collected[name].append(loss.detach())
    result = {name:torch.stack(log).mean().item() for name,log in collected.items()}
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError('Nonfinite listener-teacher training loss')
    return result


class ReadoutCache:
    def __init__(self,fold,parent,head,bank,data,profile,rule,head_weight,spectral):
        self.data = data
        self.pool = data.with_pooling(rule)
        self.baseline = corrected(data,profile,rule)
        self.bank = bank
        self.order = data.truth.argsort()
        self.fraction = head_weight
        own = rule.personal*data.bg+(1.-rule.personal)*profile
        variance = (-rule.variance*own[:,2,None,:]).clamp(-1.,1.).exp()
        self.attenuation = variance*(1.-sum(rule.mixture))
        self.rows = []
        self.spectral = []
        for i,person in enumerate(data.people):
            features,anchor,spread,fixed = bank.features(fold,parent,int(person))
            with torch.no_grad():
                learned = torch.cat([head(features[j:j+BATCH]) for j in range(0,len(features),BATCH)])
                score = standard(learned.flatten(1) @ bank.compact_audio.T)
                base = anchor+head_weight*bank.alpha*spread*(score-fixed)
                if not torch.allclose(base[:,self.order],data.current[i],atol=.0005,rtol=3e-5):
                    raise ValueError(f'{fold.held}: cached current model scores changed for listener {person}')
                self.rows.append((learned,spread,score))
                spec = spectral
                if spec in bank.weights_in_space:
                    multiplier = bank.weights_in_space[spec]
                    alternative = bank.score(features,learned,multiplier,spec,head_weight)
                    original = (1-head_weight)*fixed+head_weight*score
                    change = (bank.alpha*spread*(alternative-original))[:,self.order]
                    self.spectral.append(change*self.attenuation[i])
                else:
                    self.spectral.append(torch.zeros_like(self.baseline[i]))
        self.spectral = torch.stack(self.spectral)
        del bank.audio

    @torch.no_grad()
    def adjustment(self,net):
        updates = []
        for i,(features,spread,start) in enumerate(self.rows):
            frames = torch.cat([net(features[j:j+BATCH]) for j in range(0,len(features),BATCH)])
            new = standard(frames.flatten(1) @ self.bank.compact_audio.T)
            delta = self.fraction*self.bank.alpha*spread*(new-start)
            updates.append(delta[:,self.order]*self.attenuation[i])
        return torch.stack(updates)

    def quality(self,adjustment=None,extras=False):
        predicted = self.baseline if adjustment is None else self.baseline+adjustment
        return self.data.measure(predicted,self.pool,extras=extras)


def average(sets,f):
    return np.mean([part.quality(f(part)).mean(0) for part in sets],axis=0)


def fit(fold,parent,head,weight,training,choices,teachers,targets,valid,work,protocol):
    torch.manual_seed(SEED)
    models = {name:CompactReadout().to(fold.device) for name in MODES}
    models['teacher'].load_state_dict(models['supervised'].state_dict())
    optimizers = {name:torch.optim.AdamW(block.parameters(),lr=LR) for name,block in models.items()}
    baseline = average(valid,lambda _:None)
    best = {name:{'epoch':0,'weight':0.,'validation':baseline.tolist()} for name in MODES}
    rng = np.random.default_rng(SEED)
    logs = []
    for cycle in range(1,EPOCHS+1):
        costs = epoch(fold,parent,(head,weight),training,choices,teachers,targets,models,optimizers,rng)
        state = {'loss':costs,'epoch':cycle}
        for name,block in models.items():
            change = {id(part):part.adjustment(block) for part in valid}
            outcomes = {w:average(valid,lambda a:w*change[id(a)]) for w in MIXES}
            choice = max(MIXES,key=lambda w:round(float(outcomes[w].mean()),9))
            value = outcomes[choice]
            if float(value.mean())>np.mean(best[name]['validation'])+1e-8:
                checkpoint = work/f'{name}.pt'
                save_checkpoint(checkpoint,{'state':cpu_weights(block),'protocol':protocol,'epoch':cycle})
                best[name] = {'epoch':cycle,'weight':choice,'validation':value.tolist(),'sha256':sha(checkpoint)}
            state[name] = {str(w):v.tolist() for w,v in outcomes.items()}
        logs.append(state)
        print(f'{fold.held} epoch {cycle}: ',
              {name:(p['epoch'],p['weight'],[round(100*x,3) for x in p['validation']])
               for name,p in best.items()},flush=True)
        publish_json(work/'validation.json',{'initial':baseline.tolist(),'history':logs,'best':best})

    learned = {}
    for name,spec in best.items():
        if spec['epoch']:
            file = work/f'{name}.pt'
            if sha(file)!=spec['sha256']:
                raise ValueError(f'{fold.held}/{name}: file changed before evaluation')
            block = CompactReadout().to(fold.device).eval()
            block.load_state_dict(torch.load(file,map_location='cpu',weights_only=True)['state'])
            learned[name] = block
    return best,learned


def select_combinations(sets,learned,picks):
    tables = {id(part):{name:part.adjustment(net)*picks[name]['weight'] for name,net in learned.items()}
              for part in sets}
    candidates = [('baseline',0.),('supervised',0.),('teacher',0.)]
    candidates += [(name,a) for name in ('baseline',*MODES) for a in MIXES[1:]]

    def adjusted(part,name,a):
        delta = tables[id(part)].get(name)
        return a*part.spectral+(delta if delta is not None else 0.)

    metrics = {key:average(sets,lambda part:adjusted(part,*key)) for key in candidates}
    spectrum = max((key for key in candidates if key[0]=='baseline'),key=lambda k:round(float(metrics[k].mean()),9))
    selected = max(candidates,key=lambda k:round(float(metrics[k].mean()),9))
    summary = {str(key):m.tolist() for key,m in metrics.items()}
    return {'baseline':('baseline',0.),'supervised':('supervised',0.),'teacher':('teacher',0.),
            'spectral':spectrum,'selected':selected},summary


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotations,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s,t):w for group in trials.values() for s,t,w in group}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            snapshot = read_json(CALIBRATION/held/'comparison.json')
            prior = read_json(REFINEMENT/held/'cache.json')
            spectrum = read_json(SPECTRAL/held/'comparison.json')
            batch = tuple(read_json(TRANSFER/held/'comparison.json')['batch'])
            rule = restore(snapshot['calibration'][snapshot['selected']])
            source = prior['protocol']['source']['source']
            if (source['annotations']!=annotations or source['phone_files']!=phones
                    or snapshot['protocol']['cache']!=prior['cache_sha256']
                    or any(sha(Path(p))!=prior['cache_sha256'][k] for k,p in prior['files'].items())):
                raise ValueError(f'{held}: training source provenance mismatch')
            protocol = {'previous':snapshot['protocol'],'rules':snapshot['calibration'][snapshot['selected']],
                        'spectral':spectrum['selected'],'seed':SEED,'epochs':EPOCHS,'steps':STEPS,
                        'teacher_pool':TEACHER_POOL,'teachers':TEACHERS,'code':sha(Path(__file__))}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: listener teacher protocol changed')
                continue
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            parent,head,mean,basis,alpha,weight,pool,_,_ = load_current(fold)
            possibilities = spectral_weights(basis)
            selected_spectrum = spectrum['selected'][0]
            spectral = {k:v for k,v in possibilities.items() if k==selected_spectrum}
            references = snapshot['protocol']['references']

            def cache(key,rows):
                data = CalibrationData(prior['files'][key],device,pool)
                bank = WeightedBank(fold,rows,metadata,mean,basis,alpha,pool,spectral)
                return ReadoutCache(fold,parent,head,bank,data,data.shared(references),rule,weight,selected_spectrum)

            valid = [cache(s,[(r,t,words[r,t]) for r,t in fold.validation if r==s]) for s in fold.split_counts]
            entries = [(s,t,words[s,t]) for s,t in fold.train]
            training = TrainingAudio(fold,entries,metadata,mean,basis)
            candidates = np.column_stack((np.arange(len(training.rows)),training.control,training.hard))
            teachers = np.random.default_rng(SEED).choice(len(inputs.roster),TEACHER_POOL,replace=False)
            print(f'{held}: extracting training-only predictions from {len(teachers)} teachers',flush=True)
            targets = targets_from_listeners(fold,parent,(head,weight),training,candidates,teachers)
            picks,heads = fit(fold,parent,head,weight,training,candidates,teachers,targets,valid,work,protocol)
            modes,validation = select_combinations(valid,heads,picks)
            del valid,training,targets
            clear_device_cache()
            evaluation = cache('test',fold.test)
            change = {name:evaluation.adjustment(net)*picks[name]['weight'] for name,net in heads.items()}
            values = {}
            for tag,(name,a) in modes.items():
                update = a*evaluation.spectral+change.get(name,0.)
                values[tag] = evaluation.quality(update,extras=True)
                if tag=='selected':
                    matrix = balancing(evaluation.baseline+update,batch,evaluation.pool.temperature)
                    values['whole_selected'] = evaluation.data.measure(matrix,evaluation.pool,extras=True)
            known = np.array([[snapshot['test']['selected'][inputs.roster[p]][k] for k in METRICS]
                              for p in evaluation.data.people])
            if not np.allclose(known,values['baseline'],rtol=0.,atol=1e-6):
                raise ValueError(f'{held}: current calibrated baseline did not reproduce')
            result = {name:{inputs.roster[p]:dict(zip(METRICS,map(float,v),strict=True))
                            for p,v in zip(evaluation.data.people,arr,strict=True)} for name,arr in values.items()}
            publish_json(path,{'protocol':protocol,'teachers':teachers.tolist(),'heads':picks,
                               'configurations':modes,'validation':validation,'test':result,
                               'test_windows':len(evaluation.data.truth)})
            print(f'{held}: test', {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in values.items()},flush=True)
            del evaluation,parent,head,heads,change
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
