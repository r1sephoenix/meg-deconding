"""Train a 128-feature readout with random or phonetically similar alternatives."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_audio_projection import OUT as ACOUSTICS, ProjectedBank
from brainmagick_compact_subject import OUT as ARCHITECTURE
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import HARD_SIZE, align_metadata, hard_candidates, standard
from brainmagick_joint_word_model import METRICS as BASE_METRICS, measure
from brainmagick_mps import (BATCH, PRE, RATE, ROOT, WIN, Inputs, cpu_weights, publish_json,
                             read_json, run_lock_path, save_checkpoint)
from brainmagick_spacetime import ModifiedBrainMagick, inputs_for
from brainmagick_temporal_adapter import NORMALIZATION, OUT as ADAPTER, TemporalAdapter
from brainmagick_word_ranking import Rule, WordScores
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_compact_phonetics'
SEED, EPOCHS, STEPS, TRAIN_BATCH = 281129, 4, 48, 16
SELECT_WEIGHTS = (.25, .5, 1.)
LEARNING_RATE, HARD_COUNT, TEMPERATURE = 6e-4, 7, .09
LOCAL = slice(PRE, PRE+round(.65*RATE))
MODES = ('random', 'phonetic')
CRITERIA = ('full', 'hard')
METRICS = (*BASE_METRICS, 'random16_top1')


class CompactReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.down = nn.Linear(128, 64)
        self.temporal = nn.Conv1d(64, 64, 5, padding=2, groups=64)
        self.up = nn.Linear(64, 128)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, features):
        hidden = self.down(self.norm(features))
        hidden = self.temporal(hidden.transpose(1, 2).contiguous()).transpose(1, 2)
        return features+self.up(F.gelu(hidden))


def compact(audio, mean, basis):
    return (audio.transpose(1, 2)-mean) @ basis


def duration_controls(rows, labels, marked, hard, rng):
    stories = np.array([s for s,_ in rows])
    times = np.array([t for _,t in rows])
    duration = np.array([w['end']-w['start'] for w in marked])
    control = np.empty_like(hard)
    for i, candidates in enumerate(hard):
        allow = (labels != labels[i]) & ((stories != stories[i]) | (abs(times-times[i]) >= WIN))
        allow &= ~np.isin(labels, labels[candidates])
        for slot, alternative in enumerate(candidates):
            pool = np.flatnonzero(allow & (stories == stories[alternative]))
            if not len(pool):
                raise ValueError(f'Could not make a random duration control for {rows[i]}')
            difference = abs(duration[pool]-duration[alternative])
            # The sampled replacement comes from the closest duration matches in this story.
            top = min(12, len(pool))
            near = pool[np.argpartition(difference, top-1)[:top]]
            selected = rng.choice(near)
            control[i, slot] = selected
            allow &= labels != labels[selected]
    return control


def bank_diagnostics(marked, hard, control):
    durations = np.array([w['end']-w['start'] for w in marked])
    phonemes = [w['phones'] for w in marked]
    return {
        'duration_pair_difference_ms':float(1000*abs(durations[hard]-durations[control]).mean()),
        'phonetic_distances':{
            key:float(np.mean([Levenshtein.normalized_distance(phonemes[i], phonemes[j])
                               for i, row in enumerate(value) for j in row]))
            for key,value in (('hard',hard),('random',control))
        },
    }


class TrainingAudio:
    def __init__(self, fold, entries, metadata, mean, basis):
        self.rows = [(s,t) for s,t,_ in entries]
        marked = [metadata[r] for r in self.rows]
        words = [w for _,_,w in entries]
        labels = np.unique(words, return_inverse=True)[1]
        self.hard = hard_candidates(self.rows, words, [w['phones'] for w in marked], HARD_SIZE-1)
        self.control = duration_controls(self.rows, labels, marked, self.hard, np.random.default_rng(SEED))
        self.diagnostics = bank_diagnostics(marked, self.hard, self.control)
        self.mean, self.basis = mean, basis
        start = np.array([w['start'] for w in marked])
        end = np.array([w['end'] for w in marked])
        grid = (np.array([t for _,t in self.rows])[:,None]+np.arange(LOCAL.start,LOCAL.stop))/RATE
        self.mask = torch.as_tensor((grid >= start[:,None]-1e-7) & (grid < end[:,None]-1e-7),
                                    dtype=torch.float32, device=fold.device)
        if not torch.all(self.mask.any(1)).item():
            raise ValueError('An audio candidate has no frames in the local comparison')
        complete, inside_word = [], []
        for j in range(0,len(entries),BATCH):
            audio = compact(fold.y(self.rows[j:j+BATCH]), mean, basis)
            mask = self.mask[j:j+len(audio)]
            complete.append(F.normalize(audio.flatten(1),dim=1))
            inside_word.append(F.normalize((audio[:,LOCAL]*mask[:,:,None]).flatten(1),dim=1))
        self.full = torch.cat(complete)
        self.local = torch.cat(inside_word)

    def alternatives(self, chosen, rng):
        base = self.control[chosen]
        row_order = rng.random(base.shape).argsort(1)[:,:HARD_COUNT]
        challenging = base.copy()
        np.put_along_axis(challenging, row_order,
                          np.take_along_axis(self.hard[chosen], row_order, axis=1), axis=1)
        return dict(zip(MODES,(base,challenging),strict=True))

    def contrast(self, features, chosen, alternatives):
        pool = np.column_stack((chosen, alternatives))
        unique, index = np.unique(pool, return_inverse=True)
        candidates = torch.as_tensor(unique,device=features.device)
        ids = torch.as_tensor(index.reshape(pool.shape),device=features.device)
        full = F.normalize(features.flatten(1),dim=1) @ self.full[candidates].T
        local = features[:,LOCAL]
        local_dot = local.flatten(1) @ self.local[candidates].T
        norms = local.square().sum(-1) @ self.mask[candidates].T
        local = local_dot/norms.clamp_min(1e-8).sqrt()
        target = torch.zeros(len(features),dtype=torch.int64,device=features.device)
        return (.6*F.cross_entropy(full.gather(1,ids)/TEMPERATURE,target)
                +.4*F.cross_entropy(local.gather(1,ids)/TEMPERATURE,target))


def train_epoch(fold, parent, bank, heads, optimizers, rng):
    losses = {name:[] for name in heads}
    for _ in range(STEPS):
        chosen = rng.choice(len(bank.rows),TRAIN_BATCH,replace=False)
        people = rng.integers(len(fold.inputs.roster),size=len(chosen))
        with torch.no_grad():
            signal = parent(*inputs_for(fold,bank,chosen,people))
            starting = compact(signal,bank.mean,bank.basis)
        alternatives = bank.alternatives(chosen,rng)
        for mode, head in heads.items():
            features = head(starting)
            loss = bank.contrast(features,chosen,alternatives[mode])+.03*(features-starting).square().mean()
            optimizers[mode].zero_grad(set_to_none=True)
            loss.backward()
            optimizers[mode].step()
            losses[mode].append(loss.detach())
    values = {mode:torch.stack(log).mean().item() for mode,log in losses.items()}
    if not np.isfinite(list(values.values())).all():
        raise FloatingPointError('A compact phonetic readout produced a nonfinite training loss')
    return values


class EvaluationBank(ProjectedBank):
    def __init__(self, fold, rows, metadata, mean, basis, alpha, pooling):
        super().__init__(fold,rows,metadata,mean,{'fixed':basis})
        self.basis = basis
        self.alpha, self.pooling = alpha, pooling
        self.compact_audio = self.sound['fixed']
        labelled = self.labels.cpu().numpy()
        marked = [metadata[row] for row in self.rows]
        control = duration_controls(self.rows,labelled,marked,self.hard,np.random.default_rng(SEED+1))
        self.control = torch.as_tensor(control,device=fold.device)
        self.diagnostics = bank_diagnostics(marked,self.hard,control)
        self.ranker = WordScores(self.labels,self.indicator)

    @torch.no_grad()
    def features(self, fold, parent, person):
        wide, direct, low = [],[],[]
        for start in range(0,len(self.rows),BATCH):
            ids = np.arange(start,min(start+BATCH,len(self.rows)))
            p = np.full(len(ids),person,dtype=np.int64)
            pred = parent(*inputs_for(fold,self,ids,p))
            wide.append(pred.flatten(1) @ self.audio.T)
            direct.append(standardized := compact(pred,self.mean,self.basis))
            low.append(standardized.flatten(1) @ self.compact_audio.T)
        raw = torch.cat(wide)
        center = raw.mean(1,keepdim=True)
        spread = raw.std(1,keepdim=True)
        initial = (1-self.alpha)*raw+self.alpha*(center+standard(torch.cat(low))*spread)
        return torch.cat(direct),initial,spread,standard(torch.cat(low))

    @torch.no_grad()
    def deviation(self, head, features, spread, fixed):
        chunks = [head(features[i:i+BATCH]).flatten(1) @ self.compact_audio.T
                  for i in range(0,len(features),BATCH)]
        return self.alpha*spread*(standard(torch.cat(chunks))-fixed)

    def quality(self, score, novel):
        if novel is None:
            order = self.ranker.order(score,self.pooling)
            correct = (order==self.labels[:,None]).cpu().numpy()
            hard = torch.as_tensor(self.hard,device=self.device)
            top_hard = (score.diagonal()[:,None]>score.gather(1,hard)).all(1).cpu().numpy()
            return np.array([correct[:,0] @ self.weights,correct.any(1) @ self.weights,top_hard @ self.weights])
        result = measure(score,self,self.ranker,(self.pooling,),novel)[0]
        top_random = (score.diagonal()[:,None]>score.gather(1,self.control)).all(1).cpu().numpy()
        return np.array([*result,top_random @ self.weights])


@torch.no_grad()
def validation(cache, heads):
    results = {}
    for bank, listeners in cache:
        scores = {'baseline':[]}
        scores.update({(name,weight):[] for name in heads for weight in SELECT_WEIGHTS})
        for features, starting, spread, fixed in listeners:
            scores['baseline'].append(bank.quality(starting,None))
            for mode, head in heads.items():
                delta = bank.deviation(head,features,spread,fixed)
                for weight in SELECT_WEIGHTS:
                    scores[mode,weight].append(bank.quality(starting+weight*delta,None))
        for key, values in scores.items():
            results.setdefault(key,[]).append(np.mean(values,axis=0))
    return {key:np.mean(values,axis=0) for key,values in results.items()}


def key_score(values, criterion):
    return float(np.mean(values[:2]) if criterion=='full' else values[2])


def fit(fold, parent, train, cache, work, protocol):
    torch.manual_seed(SEED)
    heads = {mode:CompactReadout().to(fold.device).eval() for mode in MODES}
    heads['phonetic'].load_state_dict(heads['random'].state_dict())
    opts = {mode:torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE) for mode,model in heads.items()}
    picked, history = {}, []
    rng = np.random.default_rng(SEED)
    initial = validation(cache,{})['baseline']
    for mode in MODES:
        for target in CRITERIA:
            picked[f'{mode}_{target}'] = {'epoch':0,'weight':0.,'validation':initial.tolist(),'mode':mode}
    for epoch in range(1,EPOCHS+1):
        losses = train_epoch(fold,parent,train,heads,opts,rng)
        measures = validation(cache,heads)
        history.append({'epoch':epoch,'losses':losses,
                        'validation':{f'{mode}_{weight}':measures[mode,weight].tolist()
                                      for mode in heads for weight in SELECT_WEIGHTS}})
        for mode, head in heads.items():
            for target in CRITERIA:
                k = f'{mode}_{target}'
                weight = max(SELECT_WEIGHTS,key=lambda a:key_score(measures[mode,a],target))
                candidate = measures[mode,weight]
                if key_score(candidate,target)>key_score(picked[k]['validation'],target)+1e-8:
                    path = work/f'{k}.pt'
                    save_checkpoint(path,{'head':cpu_weights(head),'protocol':protocol,'epoch':epoch})
                    picked[k] = {'epoch':epoch,'weight':weight,'validation':candidate.tolist(),
                                 'mode':mode,'sha256':sha(path)}
            if epoch==EPOCHS:
                path = work/f'{mode}_matched.pt'
                save_checkpoint(path,{'head':cpu_weights(head),'protocol':protocol,'epoch':epoch})
                picked[f'{mode}_matched'] = {'epoch':epoch,'weight':1.,'mode':mode,
                                             'validation':measures[mode,1.].tolist(),'sha256':sha(path)}
        print(f'{fold.held} cycle {epoch}: val baseline {list((100*initial).round(3))}, '
              f'{ {k:(v["epoch"],v["weight"],round(100*key_score(v["validation"],k.split("_")[1]),3))
                   for k,v in picked.items() if not k.endswith("matched")} }',flush=True)
        publish_json(work/'validation.json',{'initial':initial.tolist(),'epochs':history,'selected':picked})
    return picked


@torch.no_grad()
def test(fold, parent, bank, novel, picked, work, earlier):
    result = {'baseline':[]}
    heads = {}
    for name, spec in picked.items():
        if spec['epoch']:
            path = work/f'{name}.pt'
            if sha(path)!=spec['sha256']:
                raise ValueError(f'{fold.held}/{name}: learned checkpoint changed')
            saved = torch.load(path,map_location='cpu',weights_only=True)
            head = CompactReadout().to(fold.device).eval()
            head.load_state_dict(saved['head'])
            heads[name] = head
            result[name] = []
    for p in range(len(fold.inputs.roster)):
        features, first, spread, fixed = bank.features(fold,parent,p)
        result['baseline'].append(bank.quality(first,novel))
        for name,head in heads.items():
            delta = bank.deviation(head,features,spread,fixed)
            result[name].append(bank.quality(first+picked[name]['weight']*delta,novel))
    baseline = np.asarray(result['baseline'])
    expected = np.array([[earlier[p][k] for k in BASE_METRICS] for p in fold.inputs.roster])
    if not np.allclose(baseline[:,:len(BASE_METRICS)],expected,atol=1e-6,rtol=0):
        raise ValueError(f'{fold.held}: the fixed 128-feature model failed to reproduce')
    for name in picked:
        if name not in result:
            result[name] = result['baseline']
    return {name:np.asarray(values) for name,values in result.items()}


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, tracks, _, annotations, phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s,t):w for rows in trials.values() for s,t,w in rows}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            acoustic = read_json(ACOUSTICS/held/'comparison.json')
            ref = acoustic['protocol']['source']
            selected, alpha = acoustic['rules']['audio_choice']
            if (ref['input']!=inputs.fingerprint or ref['annotations']!=annotations or ref['phone_files']!=phones
                    or ref['participants']!=inputs.roster or selected!='audio128_equalized' or not 0<alpha<=1.):
                raise ValueError(f'{held}: unexpected comparison model')
            parent_file = ARCHITECTURE/held/'compact_after_finetuning'/'rank16.pt'
            adapter_file = ADAPTER/held/f'{ref["adapter"]}.pt'
            projection = ACOUSTICS/held/'projection.pt'
            if (sha(parent_file)!=ref['weights'] or sha(adapter_file)!=ref['adapter_weights']
                    or sha(projection)!=acoustic['basis_sha256']):
                raise ValueError(f'{held}: source weights changed')
            protocol = {'source':ref,'basis':acoustic['basis_sha256'],'blend':alpha,'script':sha(Path(__file__)),
                        'blends':list(SELECT_WEIGHTS),'seed':SEED,'learning_rate':LEARNING_RATE,
                        'steps':STEPS,'epochs':EPOCHS,'n_hard_replaced':HARD_COUNT,'train_batch':TRAIN_BATCH,
                        'window_frames':[LOCAL.start,LOCAL.stop]}
            work = OUT/held
            work.mkdir(exist_ok=True)
            target = work/'comparison.json'
            if target.exists():
                previous = read_json(target)
                if previous['protocol']!=protocol or any(
                        spec['epoch'] and sha(work/f'{name}.pt')!=spec['sha256']
                        for name,spec in previous['selected'].items()):
                    raise ValueError(f'{held}: incompatible phonetic experiment already exists')
                continue
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            if len(fold.test)!=acoustic['test_windows']:
                raise ValueError(f'{held}: test size changed')
            base = torch.load(parent_file,map_location='cpu',weights_only=True)
            prior = torch.load(adapter_file,map_location='cpu',weights_only=True)
            basis = torch.load(projection,map_location='cpu',weights_only=True)
            fold.median,fold.scale,fold.y_mean,fold.y_scale = (base['normalization'][k].numpy() for k in NORMALIZATION)
            addon = TemporalAdapter(prior['dilations'])
            addon.load_state_dict(prior['adapter'])
            parent = ModifiedBrainMagick(fold,base['model'],addon).to(device).requires_grad_(False).eval()
            mean,space = basis['mean'].to(device),basis['bases'][selected].to(device)
            people = [inputs.roster.index(p) for p in ref['validation_people']]
            pooling = Rule(**ref['pooling'])
            training = [(s,t,words[s,t]) for s,t in fold.train]
            train = TrainingAudio(fold,training,metadata,mean,space)
            cache = []
            for story in fold.split_counts:
                entries = [(s,t,words[s,t]) for s,t in fold.validation if s==story]
                bank = EvaluationBank(fold,entries,metadata,mean,space,alpha,pooling)
                cache.append((bank,[bank.features(fold,parent,p) for p in people]))
                del bank.audio
            print(f'{held}: training matched readouts with {len(train.rows)} source windows',flush=True)
            picked = fit(fold,parent,train,cache,work,protocol)
            train_info = train.diagnostics
            novel = np.array([word not in {row[2] for row in training} for _,_,word in fold.test])
            del cache,bank,train
            clear_device_cache()
            held_bank = EvaluationBank(fold,fold.test,metadata,mean,space,alpha,pooling)
            values = test(fold,parent,held_bank,novel,picked,work,acoustic['test']['audio_choice'])
            chosen = {criterion:max((f'{mode}_{criterion}' for mode in MODES),
                                   key=lambda k:(key_score(picked[k]['validation'],criterion),-picked[k]['epoch']))
                      for criterion in CRITERIA}
            result = {name:{p:dict(zip(METRICS,map(float,row),strict=True))
                            for p,row in zip(inputs.roster,scores,strict=True)} for name,scores in values.items()}
            publish_json(target,{'protocol':protocol,'selected':picked,'best':chosen,'test':result,
                                 'training_banks':train_info,'test_banks':held_bank.diagnostics,
                                 'test_windows':len(fold.test)})
            print(f'{held}: test', {name:(100*value.mean(0)).round(3).tolist()
                                   for name,value in values.items()},flush=True)
            del parent,held_bank
            clear_device_cache()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
