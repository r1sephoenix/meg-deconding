"""Factorial continuation of the scratch encoder with time jitter and a direct sensor path."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, SHIFT, WIN, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import reference_rows
from brainmagick_retrieval_refinement import METRICS, OUT as REF
from brainmagick_segment_match import MANIFEST, metric
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_scratch_encoder import FRAME_CENTERS, MINI, STRIDE, WIDTH, WORD
from meg_scratch_encoder import OUT as SHORT
from meg_scratch_encoder import (Reference, ScratchEncoder, Split, TrainStory, audio_frames, combined,
                                 scratch_calibration)
from meg_scratch_encoder_longer import OUT as LONG
from retest_phone_qc import sha


OUT = SHORT/'jitter_and_direct'
MODES = {'continued':(False,False),'jitter':(True,False),'direct':(False,True),'both':(True,True)}
SEED, EPOCHS, STEPS, CHECK_EVERY = 281154, 12, 36, 4
OFFSETS = (-18,-9,0,9,18)
MAIN_LR, PATH_LR = .00038,.00085


class DirectEncoder(ScratchEncoder):
    def __init__(self,prior,people,phones,channels):
        super().__init__(prior,people,phones)
        self.direct = nn.Sequential(nn.Conv1d(channels,32,1),nn.GroupNorm(4,32),nn.GELU(),
                                    nn.Conv1d(32,WIDTH,7,padding=3,stride=STRIDE))
        nn.init.zeros_(self.direct[-1].weight)
        nn.init.zeros_(self.direct[-1].bias)

    def forward(self,signal,who,phone=False):
        spatial = (self.spatial_prior+self.sensor).softmax(1) @ signal
        filters = torch.cat((self.short(spatial),self.wide(spatial)),dim=1)
        z = self.norm((filters+self.direct(signal)).transpose(1,2))
        gain,bias = self.listen(who).unsqueeze(1).chunk(2,dim=-1)
        z = self.time(z*(1+.5*gain.tanh())+bias+self.position)
        return (self.neural(z),self.phones(z)) if phone else self.neural(z)


def supported(fold,row):
    s,t,_ = row
    if t+min(OFFSETS)<0 or t+max(OFFSETS)+WIN>len(fold.inputs.audio[s]):
        return False
    first,last = t+min(OFFSETS),t+max(OFFSETS)
    return all(fold.inputs.window_start(s,first,p)>=0 and
               fold.inputs.window_start(s,last,p)+WIN<=len(fold.inputs.meg[p,s]) for p in fold.inputs.roster)


class JitterStory(TrainStory):
    def __init__(self,fold,entries,metadata,mean,basis):
        super().__init__(fold,entries,metadata,mean,basis)
        self.views = {0:(self.targets,self.full,self.near,self.phones,WORD)}
        for d in (n for n in OFFSETS if n):
            near = slice(WORD.start-d//STRIDE,WORD.stop-d//STRIDE)
            target = audio_frames(fold,[(s,t+d) for s,t in self.rows],mean,basis)
            a = F.normalize(target.flatten(1),dim=1)
            b = F.normalize(target[:,near].flatten(1),dim=1)
            grid = FRAME_CENTERS+d
            phones = np.stack([fold.targets[r][0][grid.clip(0,WIN-SHIFT-1)] for r in self.rows])
            phones[:,(grid<0)|(grid>=WIN-SHIFT)] = -1
            label = torch.as_tensor(phones,device=fold.device,dtype=torch.long)
            self.views[d] = target,a,b,label,near


def setup_models(fold,parameters):
    result,optimizers = {},{}
    for mode,(_,direct) in MODES.items():
        torch.manual_seed(SEED)
        core = parameters['model']
        arguments = (core['spatial_prior'],len(fold.inputs.roster),len(fold.phone_symbols))
        net = DirectEncoder(*arguments,len(fold.inputs.channels)) if direct else ScratchEncoder(*arguments)
        state = net.load_state_dict(core,strict=not direct)
        if direct and (state.unexpected_keys or any(not k.startswith('direct.') for k in state.missing_keys)):
            raise ValueError(f'{fold.held}: scratch weights do not fit the direct sensor variant')
        net.to(fold.device)
        common = [p for n,p in net.named_parameters() if not n.startswith('direct.')]
        groups = [{'params':common,'lr':MAIN_LR}]
        if direct:
            groups.append({'params':net.direct.parameters(),'lr':PATH_LR})
        result[mode] = net
        optimizers[mode] = torch.optim.AdamW(groups,weight_decay=.014)
    return result,optimizers


def train_epoch(fold,training,models,opts,n):
    rng = np.random.default_rng(SEED+n)
    jitter = np.random.default_rng(SEED+10_000+n)
    costs = {k:[] for k in models}
    for model in models.values():
        model.train()
    for i in range(STEPS):
        story = training[i%len(training)]
        ids = rng.choice(len(story.rows),MINI,replace=False)
        p = rng.integers(len(fold.inputs.roster),size=MINI)
        who = torch.as_tensor(p,device=fold.device)
        shape = (MINI,len(fold.inputs.channels),1)
        mask = torch.as_tensor(rng.random(shape)>.055,device=fold.device)
        columns,index = story.draw(ids,rng,True,fold.device)
        target = torch.zeros(len(ids),device=fold.device,dtype=torch.long)
        delta = int(jitter.choice(OFFSETS))
        inputs = {d:fold.x([(story.rows[j][0],story.rows[j][1]+d) for j in ids],p)*mask for d in {0,delta}}
        for k,model in models.items():
            d = delta if MODES[k][0] else 0
            audio,full,near,labels,interval = story.views[d]
            torch.manual_seed(SEED+100*n+i)
            z,phones = model(inputs[d],who,True)
            broad = F.normalize(z.flatten(1),dim=1) @ full[columns].T
            local = F.normalize(z[:,interval].flatten(1),dim=1) @ near[columns].T
            logits = (.72*broad+.28*local).gather(1,index)
            retrieval = F.cross_entropy(logits/.080,target)
            frame = 1.-F.cosine_similarity(z,audio[ids],dim=-1)
            label = labels[ids]
            phone = F.cross_entropy(phones.transpose(1,2),label,ignore_index=-1,reduction='sum')
            phone = phone/(label>=0).sum().clamp_min(1)
            loss = retrieval+.20*(.65*frame.mean()+.35*frame[:,interval].mean())+.12*phone
            opts[k].zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opts[k].step()
            costs[k].append(loss.detach())
    result = {k:torch.stack(v).mean().item() for k,v in costs.items()}
    if not np.isfinite(list(result.values())).all():
        raise FloatingPointError(f'{fold.held}: nonfinite continued-training loss')
    return result


def fit(fold,training,valid,models,opts,work,protocol):
    history,chosen = [],{}
    resume = work/'resume.pt'
    if resume.exists():
        state = torch.load(resume,map_location='cpu',weights_only=True)
        if state['protocol']!=protocol:
            raise ValueError(f'{fold.held}: checkpoint came from a different continuation')
        for name,model in models.items():
            model.load_state_dict(state['models'][name])
            opts[name].load_state_dict(state['optimizers'][name])
        history,chosen = state['history'],state['selected']
    for n in range(len(history)+1,EPOCHS+1):
        scale = .30+.70*(1+np.cos(np.pi*(n-1)/(EPOCHS-1)))/2
        for optim in opts.values():
            for group,base in zip(optim.param_groups,(MAIN_LR,PATH_LR)):
                group['lr'] = float(scale*base)
        record = {'epoch':n,'loss':train_epoch(fold,training,models,opts,n)}
        if n%CHECK_EVERY==0:
            record['validation'] = {}
            for k,model in models.items():
                values = np.mean([v.measure(v.queries(model,v.rows)).mean(0)
                                  for v in valid.values()],axis=0).tolist()
                record['validation'][k] = values
                if k not in chosen or metric(values)>metric(chosen[k]['validation']):
                    path = work/f'{k}_{n:02}.pt'
                    save_checkpoint(path,{'model':cpu_weights(model),'protocol':protocol})
                    chosen[k] = {'epoch':n,'file':path.name,'sha256':sha(path),'validation':values}
        history.append(record)
        save_checkpoint(resume,{'models':{k:cpu_weights(m) for k,m in models.items()},
                                'optimizers':{k:o.state_dict() for k,o in opts.items()},
                                'history':history,'selected':chosen,'protocol':protocol})
        publish_json(work/'training.json',{'history':history,'selected':chosen})
        print(f'{fold.held}: extra epoch {n}/{EPOCHS}, '
              f'picks { {k:v["epoch"] for k,v in chosen.items()} }',flush=True)
    for k,model in models.items():
        path = work/chosen[k]['file']
        if sha(path)!=chosen[k]['sha256']:
            raise ValueError(f'{fold.held}/{k}: selected weights changed')
        state = torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model'])
    return chosen


def collect_scores(fold,inputs,trials,tracks,metadata,mean,basis,valid,entries,cache,config,
                   models,prior,old_ensemble):
    reference = Reference(inputs,fold.held,trials,tracks,metadata,config,fold.device)
    files = cache['files']
    anchors = {s:reference.anchor(files[s],rows) for s,rows in entries.items()}
    test = Split(fold,fold.test,mean,basis,files['test'])
    anchor,rule = reference.anchor(files['test'],fold.test)
    refs = reference_rows(fold,fold.held)
    previous = prior['test']
    people = [inputs.roster[p] for p in test.data.people]

    def unpack(values):
        return np.asarray([[values[p][m] for m in METRICS] for p in people])

    baseline = test.data.measure(anchor,rule,True)
    if not np.allclose(baseline,unpack(previous['baseline']),atol=1e-6,rtol=0):
        raise ValueError(f'{fold.held}: calibrated BrainMagick test does not reproduce')
    expected = np.mean([valid[s].data.measure(*parameters).mean(0) for s,parameters in anchors.items()],axis=0)
    if not np.allclose(expected,config['validation'],atol=1e-6,rtol=0):
        raise ValueError(f'{fold.held}: calibrated BrainMagick validation does not reproduce')
    scores = {'baseline':baseline,'previous':unpack(previous['scratch']),
              'previous_ensemble':unpack(old_ensemble['test']['combined'])}
    settings = {}
    mixes = (0.,.05,.12,.25,.45)
    for k,model in models.items():
        pars,raws,profile,val = scratch_calibration(model,fold,valid)
        candidates = {}
        for weight in mixes:
            measured = []
            for s,part in valid.items():
                base,pool = anchors[s]
                other = part.calibrated(raws[s],profile[s],pars[0])
                measured.append(part.data.measure(combined(base,other,weight),pool).mean(0))
            candidates[weight] = np.mean(measured,axis=0).tolist()
        chosen = max(mixes,key=lambda w:metric(candidates[w]))
        raw = test.queries(model,test.rows)
        other = test.calibrated(raw,test.profile(model,refs),pars[0])
        scores[k] = test.measure(other,pars[1],pars[2],True)
        scores[f'{k}_ensemble'] = test.data.measure(combined(anchor,other,chosen),rule,True)
        settings[k] = {'calibration':pars,'single_validation':val,'blend':chosen,
                       'ensemble_validation':candidates[chosen]}
        print(f'{fold.held}: {k}, standalone '
              f'{(100*scores[k].mean(0)[:2]).round(2)}, ensemble '
              f'{(100*scores[f"{k}_ensemble"].mean(0)[:2]).round(2)}, weight {chosen}',flush=True)
    old_val = old_ensemble['validation_mixture'][str(old_ensemble['blend'])]
    best_pure = max(('previous',*MODES),key=lambda k:metric(
        prior['scratch_validation'] if k=='previous' else settings[k]['single_validation']))
    best_ensemble = max(('previous_ensemble',*(f'{k}_ensemble' for k in MODES)),key=lambda k:metric(
        old_val if k=='previous_ensemble' else settings[k.removesuffix('_ensemble')]['ensemble_validation']))
    scores['selected'] = scores[best_pure]
    scores['selected_ensemble'] = scores[best_ensemble]
    results = {k:{p:dict(zip(METRICS,map(float,r),strict=True))
                  for p,r in zip(people,m,strict=True)} for k,m in scores.items()}
    return results,settings,best_pure,best_ensemble


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotations,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s,t):w for pile in trials.values() for s,t,w in pile}
    configs = read_json(MANIFEST)['late_audio']
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            prior = read_json(LONG/held/'comparison.json')
            earlier = read_json(SHORT/held/'comparison.json')
            cache = read_json(REF/held/'cache.json')
            cfg = configs[held]
            src = cache['protocol']['source']['source']
            if (src['annotations']!=annotations or src['phone_files']!=phones
                    or earlier['protocol']['cache']!=cache['cache_sha256']
                    or prior['protocol']['short']!=earlier['protocol'] or earlier['protocol']['control']!=cfg):
                raise ValueError(f'{held}: pretrained scratch comparison used different data')
            initial = prior['selected']
            root = LONG if initial['phase']=='longer' else SHORT
            checkpoint = root/held/initial['file']
            if sha(checkpoint)!=initial['sha256']:
                raise ValueError(f'{held}: scratch weight changed')
            protocol = {'source':prior['protocol'],'weights':initial['sha256'],'offsets':list(OFFSETS),
                        'epochs':EPOCHS,'steps':STEPS,'seed':SEED,'code':sha(Path(__file__))}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: prior adaptation does not match')
                continue
            if any(sha(Path(f))!=cache['cache_sha256'][s] for s,f in cache['files'].items()):
                raise ValueError(f'{held}: comparison caches changed')
            trained = torch.load(checkpoint,map_location='cpu',weights_only=True)
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            fold.median,fold.scale,fold.y_mean,fold.y_scale = (
                trained[k].numpy() for k in ('sensor_median','sensor_scale','wav_mean','wav_scale'))
            mean,basis = trained['audio_mean'].to(device),trained['audio_basis'].to(device)
            models,opts = setup_models(fold,trained)
            parts = {story:[(s,t,words[s,t]) for s,t in fold.train if s==story] for story in fold.split_counts}
            subset = {s:[r for r in rows if supported(fold,r)] for s,rows in parts.items()}
            training = [JitterStory(fold,rows,metadata,mean,basis) for rows in subset.values()]
            entries = {story:[(s,t,words[s,t]) for s,t in fold.validation if s==story] for story in fold.split_counts}
            valid = {s:Split(fold,rows,mean,basis,cache['files'][s]) for s,rows in entries.items()}
            print(f'{held}: starting four matched variants from checkpoint {initial["epoch"]}',flush=True)
            selected = fit(fold,training,valid,models,opts,work,protocol)
            del training,opts
            clear_device_cache()
            def score(record):
                return metric(record['validation_mixture'][str(record['blend'])])
            old_blend = prior if score(prior)>score(earlier) else earlier
            results,settings,pure,ensemble = collect_scores(fold,inputs,trials,tracks,metadata,mean,basis,valid,
                                                            entries,cache,cfg,models,prior,old_blend)
            counts = {s:[len(parts[s]),len(subset[s])] for s in parts}
            params = {k:sum(p.numel() for p in m.parameters()) for k,m in models.items()}
            publish_json(path,{'protocol':protocol,'selected':selected,'settings':settings,'test':results,
                               'windows':len(fold.test),'training_rows':counts,'parameters':params,
                               'best_pure':pure,'best_ensemble':ensemble,'start_epoch':initial['epoch']})
            print(f'{held}: validation selected {pure} and {ensemble}',flush=True)
            del valid,models
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=BIRCH_TRAIN,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
