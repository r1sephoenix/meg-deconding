"""Continue the scratch model when its short-budget learning curves are still rising."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata
from brainmagick_mps import RATE, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import reference_rows
from brainmagick_retrieval_refinement import METRICS, OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST, metric
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_scratch_encoder import EPOCHS as SHORT, OUT as ORIGINAL
from meg_scratch_encoder import (Reference, ScratchEncoder, Split, TrainStory, blend_validation,
                                 combined, scratch_calibration, train_epoch)
from retest_phone_qc import sha


OUT = ORIGINAL/'longer'
EPOCHS = 52
CHECKS = (30,36,42,48,EPOCHS)
MAX_LR = .00060


def fit(model,parameters,source,previous,fold,train,valid,work,protocol):
    opt = torch.optim.AdamW(model.parameters(),lr=MAX_LR,weight_decay=.014)
    resume = work/'resume.pt'
    if resume.exists():
        state = torch.load(resume,map_location='cpu',weights_only=True)
        if state['protocol']!=protocol:
            raise ValueError(f'{fold.held}: longer resume used different training data')
        best,history = state['best'],state['history']
    else:
        state = source
        best = {**previous,'phase':'initial'}
        history = []
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    del state
    for epoch in range(SHORT+len(history)+1,EPOCHS+1):
        tick = perf_counter()
        step = (epoch-SHORT-1)/(EPOCHS-SHORT-1)
        opt.param_groups[0]['lr'] = float(MAX_LR*(.23+.77*(1+np.cos(np.pi*step))/2))
        row = {'epoch':epoch,'training':train_epoch(fold,model,train,opt,epoch)}
        if epoch in CHECKS:
            val = np.mean([v.measure(v.queries(model,v.rows)).mean(0) for v in valid.values()],axis=0).tolist()
            row['validation'] = val
            if metric(val)>metric(best['validation']):
                path = work/f'epoch_{epoch:02}.pt'
                save_checkpoint(path,{'protocol':protocol,'model':cpu_weights(model),**parameters})
                best = {'epoch':epoch,'validation':val,'sha256':sha(path),'file':path.name,'phase':'longer'}
        row['seconds'] = perf_counter()-tick
        history.append(row)
        save_checkpoint(resume,{'protocol':protocol,'model':cpu_weights(model),
                                'optimizer':opt.state_dict(),'history':history,'best':best})
        publish_json(work/'training.json',{'history':history,'best':best})
        note = f', validation {(100*np.array(val)).round(2)}' if 'validation' in row else ''
        print(f'{fold.held}: epoch {epoch}/{EPOCHS}, loss {row["training"]["total"]:.3f}{note}',flush=True)
    return best


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotation,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s,t):w for pile in trials.values() for s,t,w in pile}
    configs = read_json(MANIFEST)['late_audio']
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            early = ORIGINAL/held
            previous = read_json(early/'comparison.json')
            cache = read_json(REFINEMENT/held/'cache.json')
            source = cache['protocol']['source']['source']
            if (source['annotations']!=annotation or source['phone_files']!=phones
                    or previous['protocol']['cache']!=cache['cache_sha256']
                    or previous['protocol']['control']!=configs[held]):
                raise ValueError(f'{held}: source of the 26-epoch evaluation changed')
            checkpoint,history = early/'resume.pt',read_json(early/'training.json')
            choice = history['best']
            protocol = {'short':previous['protocol'],'resumed':sha(checkpoint),'code':sha(Path(__file__)),
                        'epochs':EPOCHS,'checkpoints':list(CHECKS),'lr':MAX_LR}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: incompatible longer comparison')
                continue
            if any(sha(Path(file))!=cache['cache_sha256'][s] for s,file in cache['files'].items()):
                raise ValueError(f'{held}: frozen comparison scores changed')
            final = torch.load(checkpoint,map_location='cpu',weights_only=True)
            selected_path = early/choice['file']
            if (len(final['history'])!=SHORT or final['protocol']!=previous['protocol']
                    or choice!=previous['selected'] or sha(selected_path)!=choice['sha256']):
                raise ValueError(f'{held}: 26-epoch checkpoints failed their provenance checks')
            selected = torch.load(selected_path,map_location='cpu',weights_only=True)
            pars = {k:v for k,v in selected.items() if k not in ('protocol','model')}
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            fold.median,fold.scale,fold.y_mean,fold.y_scale = (
                pars[k].numpy() for k in ('sensor_median','sensor_scale','wav_mean','wav_scale'))
            mean,basis = pars['audio_mean'].to(device),pars['audio_basis'].to(device)
            model = ScratchEncoder(selected['model']['spatial_prior'],len(inputs.roster),len(fold.phone_symbols)).to(device)
            entries = {s:[(r,t,words[r,t]) for r,t in fold.validation if r==s] for s in fold.split_counts}
            valid = {s:Split(fold,r,mean,basis,cache['files'][s]) for s,r in entries.items()}
            train = [TrainStory(fold,[(s,t,words[s,t]) for s,t in fold.train if s==story],metadata,mean,basis)
                     for story in fold.split_counts]
            best = fit(model,pars,final,choice,fold,train,valid,work,protocol)
            del train,final,selected
            clear_device_cache()
            if best['phase']=='initial':
                results = {k:previous[k] for k in ('scratch_calibration','scratch_validation',
                                                   'validation_mixture','blend','test')}
            else:
                weight_file = work/best['file']
                if sha(weight_file)!=best['sha256']:
                    raise ValueError(f'{held}: selected longer checkpoint changed')
                model.load_state_dict(torch.load(weight_file,map_location='cpu',weights_only=True)['model'])
                params,raws,profiles,scratch_val = scratch_calibration(model,fold,valid)
                reference = Reference(inputs,held,trials,tracks,metadata,configs[held],device)
                w,validation = blend_validation(reference,valid,entries,cache['files'],raws,profiles,params[0])
                if not np.allclose(validation[0.],configs[held]['validation'],atol=1e-6,rtol=0.):
                    raise ValueError(f'{held}: working BrainMagick validation scores changed')
                test = Split(fold,fold.test,mean,basis,cache['files']['test'])
                raw = test.queries(model,test.rows)
                profile = test.profile(model,reference_rows(fold,held))
                scratch = test.calibrated(raw,profile,params[0])
                times = np.asarray([t for _,t,_ in fold.test])
                if np.min(abs(times-np.roll(times,len(times)//2)))<30*RATE:
                    raise ValueError(f'{held}: displaced MEG windows are too close to the target')
                shifted = test.calibrated(raw.roll(len(test.rows)//2,dims=1),profile,params[0])
                base,pool = reference.anchor(cache['files']['test'],fold.test)
                rates = {'baseline':test.data.measure(base,pool,True),
                         'scratch':test.measure(scratch,params[1],params[2],True),
                         'combined':test.data.measure(combined(base,scratch,w),pool,True),
                         'scratch_shifted':test.measure(shifted,params[1],params[2],True)}
                people = [inputs.roster[j] for j in test.data.people]
                old = np.array([[previous['test']['baseline'][p][m] for m in METRICS] for p in people])
                if not np.allclose(old,rates['baseline'],atol=1e-6,rtol=0.):
                    raise ValueError(f'{held}: working BrainMagick did not reproduce')
                result = {k:{p:dict(zip(METRICS,map(float,v),strict=True))
                             for p,v in zip(people,r,strict=True)} for k,r in rates.items()}
                results = {'scratch_calibration':params,'scratch_validation':scratch_val,
                           'validation_mixture':validation,'blend':w,'test':result}
                del test,reference
            publish_json(path,{'protocol':protocol,'selected':best,'windows':previous['windows'],
                               'parameters':previous['parameters'],**results})
            means = {k:[round(100*np.mean([r[m] for r in v.values()]),3) for m in METRICS[:2]]
                     for k,v in results['test'].items()}
            print(f'{held}: selected epoch {best["epoch"]}, blend {results["blend"]}, test {means}',flush=True)
            del model,valid
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=BIRCH_TRAIN,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
