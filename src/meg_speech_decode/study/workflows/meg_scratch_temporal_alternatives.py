"""Train U-Net and spectral temporal MEG encoders with a matched scratch budget."""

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
from brainmagick_mps import RATE, Inputs, publish_json, read_json, run_lock_path
from brainmagick_retrieval_cache import reference_rows
from brainmagick_retrieval_refinement import METRICS, OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST, metric
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_scratch_encoder import (EPOCHS, OUT as INITIAL, POINTS, SEED, WIDTH,
                                 Reference, ScratchEncoder, Split, TemporalBlock,
                                 TrainStory, combined, fit, scratch_calibration)
from meg_scratch_encoder_longer import OUT as LONGER
from retest_phone_qc import sha


OUT = INITIAL/'temporal_alternatives'
MODES = ('unet','spectral')
MIXES = (0.,.05,.12,.25,.45,.70)


class TemporalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = TemporalBlock(1,False)
        self.middle = TemporalBlock(2,False)
        self.low = nn.Sequential(TemporalBlock(1,False),TemporalBlock(2,False))
        self.down = nn.ModuleList(nn.Conv1d(WIDTH,WIDTH,5,stride=2,padding=2) for _ in range(2))
        self.merge = nn.ModuleList(nn.Linear(2*WIDTH,WIDTH) for _ in range(2))
        self.up = nn.ModuleList((TemporalBlock(1,False),TemporalBlock(1,False)))

    def forward(self,z):
        high = self.high(z)
        middle = self.middle(self.down[0](high.transpose(1,2)).transpose(1,2))
        low = self.low(self.down[1](middle.transpose(1,2)).transpose(1,2))
        state = low
        for saved,mix,recover in zip((middle,high),self.merge,self.up,strict=True):
            raised = F.interpolate(state.transpose(1,2),size=saved.shape[1],mode='linear',
                                   align_corners=False).transpose(1,2)
            state = recover(saved+mix(torch.cat((saved,raised),dim=-1)))
        return state


def cosine_basis():
    time = (torch.arange(POINTS,dtype=torch.float32)+.5)[:,None]
    frequency = torch.arange(POINTS,dtype=torch.float32)[None]
    basis = torch.cos(torch.pi*time*frequency/POINTS)*(2/POINTS)**.5
    basis[:,0] *= .5**.5
    return basis


class SpectralBlock(nn.Module):
    def __init__(self,basis):
        super().__init__()
        self.register_buffer('basis',basis)
        self.norm = nn.LayerNorm(WIDTH)
        self.inward = nn.Linear(WIDTH,WIDTH)
        self.gains = nn.Parameter(.25*torch.randn(POINTS,WIDTH))
        self.outward = nn.Linear(WIDTH,WIDTH)
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.GELU(),
                                 nn.Dropout(.08),nn.Linear(2*WIDTH,WIDTH))
        self.dropout = nn.Dropout(.08)

    def forward(self,z):
        wave = self.inward(self.norm(z))
        spectrum = self.basis.T @ wave
        filtered = self.basis @ (self.gains.tanh()*spectrum)
        z = z+self.dropout(self.outward(filtered))
        return z+.5*self.dropout(self.mlp(z))


def make_network(mode,prior,fold):
    torch.manual_seed(SEED)
    model = ScratchEncoder(prior,len(fold.inputs.roster),len(fold.phone_symbols))
    if mode=='unet':
        model.time = TemporalUNet()
    else:
        basis = cosine_basis()
        model.time = nn.Sequential(*(SpectralBlock(basis.clone()) for _ in range(4)))
    return model.to(fold.device)


def evaluate(fold,models,valid,entries,cache,config,prior_short,prior_long,reference,mean,basis):
    files = cache['files']
    anchors = {s:reference.anchor(files[s],r) for s,r in entries.items()}
    test = Split(fold,fold.test,mean,basis,files['test'])
    base,pool = reference.anchor(files['test'],fold.test)
    refs = reference_rows(fold,fold.held)
    people = [fold.inputs.roster[p] for p in test.data.people]
    baseline = test.data.measure(base,pool,True)

    def unzip(view):
        return np.array([[view[p][m] for m in METRICS] for p in people])

    if not np.allclose(baseline,unzip(prior_short['test']['baseline']),atol=1e-6,rtol=0):
        raise ValueError(f'{fold.held}: reference BrainMagick on the held story changed')
    test_ref = np.mean([v.data.measure(*anchors[s]).mean(0) for s,v in valid.items()],axis=0)
    if not np.allclose(test_ref,config['validation'],atol=1e-6,rtol=0):
        raise ValueError(f'{fold.held}: reference BrainMagick on validation changed')
    old_a = prior_short['validation_mixture'][str(prior_short['blend'])]
    old_b = prior_long['validation_mixture'][str(prior_long['blend'])]
    old = prior_long if metric(old_b)>metric(old_a) else prior_short
    metrics = {'baseline':baseline,'scratch_26':unzip(prior_short['test']['scratch']),
               'scratch_52':unzip(prior_long['test']['scratch']),
               'previous_ensemble':unzip(old['test']['combined'])}
    timestamps = np.array([t for _,t,_ in fold.test])
    shift = len(test.rows)//2
    if np.min(abs(timestamps-np.roll(timestamps,shift)))<30*RATE:
        raise ValueError(f'{fold.held}: displaced test windows overlap the target in time')
    choices = {}
    for mode,model in models.items():
        calibration,raw,profile,quality = scratch_calibration(model,fold,valid)
        inner = {w:[] for w in MIXES}
        for s,split in valid.items():
            x,rule = anchors[s]
            y = split.calibrated(raw[s],profile[s],calibration[0])
            for w in MIXES:
                inner[w].append(split.data.measure(combined(x,y,w),rule).mean(0))
        averaged = {w:np.mean(v,axis=0).tolist() for w,v in inner.items()}
        chosen = max(MIXES,key=lambda w:metric(averaged[w]))
        held_meg = test.queries(model,test.rows)
        background = test.profile(model,refs)
        score = test.calibrated(held_meg,background,calibration[0])
        displaced = test.calibrated(held_meg.roll(shift,dims=1),background,calibration[0])
        metrics[mode] = test.measure(score,*calibration[1:],True)
        metrics[f'{mode}_swapped'] = test.measure(displaced,*calibration[1:],True)
        metrics[f'{mode}_ensemble'] = test.data.measure(combined(base,score,chosen),pool,True)
        choices[mode] = {'calibration':calibration,'validation':quality,
                         'blend':chosen,'ensemble_validation':averaged[chosen]}
        print(f'{fold.held}: {mode}, standalone {(100*metrics[mode].mean(0)[:2]).round(2)}, '
              f'ensemble {(100*metrics[f"{mode}_ensemble"].mean(0)[:2]).round(2)}',flush=True)
    options = {'previous_ensemble':old['validation_mixture'][str(old['blend'])]}
    options.update({f'{mode}_ensemble':v['ensemble_validation'] for mode,v in choices.items()})
    selected = max(options,key=lambda k:metric(options[k]))
    metrics['selected_ensemble'] = metrics[selected]
    return {k:{p:dict(zip(METRICS,map(float,r),strict=True))
               for p,r in zip(people,v,strict=True)} for k,v in metrics.items()},choices,selected


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotations,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s,t):w for group in trials.values() for s,t,w in group}
    configs = read_json(MANIFEST)['late_audio']
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            base = read_json(INITIAL/held/'comparison.json')
            long = read_json(LONGER/held/'comparison.json')
            cache = read_json(REFINEMENT/held/'cache.json')
            config = configs[held]
            source = cache['protocol']['source']['source']
            if (source['annotations']!=annotations or source['phone_files']!=phones
                    or base['protocol']['cache']!=cache['cache_sha256']
                    or long['protocol']['short']!=base['protocol'] or base['protocol']['control']!=config):
                raise ValueError(f'{held}: training or test data differ from the scratch controls')
            protocol = {'matched':base['protocol'],'source_short':base['selected']['sha256'],
                        'source_long':long['selected']['sha256'],'epochs':EPOCHS,'code':sha(Path(__file__))}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: a different alternative comparison already exists')
                continue
            if any(sha(Path(p))!=cache['cache_sha256'][s] for s,p in cache['files'].items()):
                raise ValueError(f'{held}: archived score files changed')
            checkpoint = INITIAL/held/base['selected']['file']
            if sha(checkpoint)!=base['selected']['sha256']:
                raise ValueError(f'{held}: normalization checkpoint changed')
            archive = torch.load(checkpoint,map_location='cpu',weights_only=True)
            pars = {k:v for k,v in archive.items() if k not in ('model','protocol')}
            prior = archive['model']['spatial_prior']
            del archive
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            fold.median,fold.scale,fold.y_mean,fold.y_scale = (
                pars[k].numpy() for k in ('sensor_median','sensor_scale','wav_mean','wav_scale'))
            mean,basis = pars['audio_mean'].to(device),pars['audio_basis'].to(device)
            train = [TrainStory(fold,[(s,t,words[s,t]) for s,t in fold.train if s==story],metadata,mean,basis)
                     for story in fold.split_counts]
            entries = {s:[(r,t,words[r,t]) for r,t in fold.validation if r==s] for s in fold.split_counts}
            valid = {s:Split(fold,rows,mean,basis,cache['files'][s]) for s,rows in entries.items()}
            networks,chosen = {},{}
            for mode in MODES:
                print(f'{held}: training {mode} from random weights',flush=True)
                model = make_network(mode,prior,fold)
                folder = work/mode
                folder.mkdir(exist_ok=True)
                best = fit(fold,model,train,list(valid.values()),folder,{**protocol,'mode':mode},pars)
                networks[mode] = model
                chosen[mode] = {**best,'parameters':sum(p.numel() for p in model.parameters())}
            del train
            clear_device_cache()
            reference = Reference(inputs,held,trials,tracks,metadata,config,device)
            results,options,selected = evaluate(fold,networks,valid,entries,cache,config,base,long,reference,mean,basis)
            publish_json(path,{'protocol':protocol,'windows':len(fold.test),'picked':chosen,'choices':options,
                               'selected':selected,'test':results})
            print(f'{held}: selected ensemble {selected}',flush=True)
            del networks,reference,valid,model
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=BIRCH_TRAIN,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
