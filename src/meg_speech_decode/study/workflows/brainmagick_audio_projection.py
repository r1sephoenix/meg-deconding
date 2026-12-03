"""Compare full and low-dimensional audio matching in the improved BrainMagick."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_compact_subject import OUT as ARCHITECTURE
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, standard
from brainmagick_joint_word_model import METRICS, OUT as JOINT, measure
from brainmagick_mps import BATCH, ROOT, Inputs, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_spacetime import ModifiedBrainMagick, inputs_for
from brainmagick_temporal_adapter import CandidateBank, NORMALIZATION, OUT as ADAPTER, TemporalAdapter
from brainmagick_word_ranking import Rule, WordScores
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_audio_projection'
SEED, FIT_WINDOWS, SAMPLES_PER_WINDOW = 281128, 256, 24
PROJECTIONS = {'audio32':(32,0.), 'audio128':(128,0.), 'audio128_equalized':(128,.25)}
MIX = (.20,.50,.80,1.)


@torch.no_grad()
def fit_bases(fold):
    rng = np.random.default_rng(SEED)
    selected = rng.choice(len(fold.train), min(FIT_WINDOWS,len(fold.train)),replace=False)
    points = []
    for i in range(0,len(selected),BATCH):
        rows = [fold.train[j] for j in selected[i:i+BATCH]]
        audio = fold.y(rows)
        time = torch.as_tensor(np.sort(rng.choice(audio.shape[-1],SAMPLES_PER_WINDOW,replace=False)),
                               device=fold.device)
        points.append(audio.index_select(-1,time).transpose(1,2).flatten(0,1).cpu())
    x = torch.cat(points)
    mean = x.mean(0)
    centered = x-mean
    vals, vecs = torch.linalg.eigh(centered.T@centered/len(centered))
    values = vals.flip(0)
    vectors = vecs.flip(1)
    projections = {}
    for name,(d,power) in PROJECTIONS.items():
        rel = (values[:d]/values[0]).clamp_min(1e-3)
        projections[name] = vectors[:,:d]*rel.pow(-power)
    variance = {name:float(values[:d].sum()/values.clamp_min(0).sum())
                for name,(d,_) in PROJECTIONS.items()}
    return mean,projections,variance


def project(audio, mean, basis):
    return ((audio.transpose(1,2)-mean) @ basis).flatten(1)


class ProjectedBank(CandidateBank):
    def __init__(self, fold, rows, metadata, mean, bases):
        super().__init__(fold, rows, metadata)
        self.mean = mean
        self.bases = bases
        self.sound = {name:[] for name in bases}
        for start in range(0,len(rows),BATCH):
            audio = fold.y(self.rows[start:start+BATCH])
            for name, basis in bases.items():
                self.sound[name].append(F.normalize(project(audio,mean,basis),dim=1))
        self.sound = {name:torch.cat(parts) for name,parts in self.sound.items()}


@torch.no_grad()
def compare(fold, model, bank, people, pooling, configurations, novel=None):
    words = WordScores(bank.labels,bank.indicator)
    results = {key:[] for key in configurations}
    for person in people:
        supplied = {key:[] for key in ('baseline',*bank.bases)}
        for start in range(0,len(bank.rows),BATCH):
            ids = np.arange(start,min(start+BATCH,len(bank.rows)))
            p = np.full(len(ids),person,dtype=np.int64)
            pred = model(*inputs_for(fold,bank,ids,p))
            supplied['baseline'].append(pred.flatten(1)@bank.audio.T)
            for name,basis in bank.bases.items():
                supplied[name].append(project(pred,bank.mean,basis)@bank.sound[name].T)
        raw = torch.cat(supplied['baseline'])
        center = raw.mean(1,keepdim=True)
        scale = raw.std(1,keepdim=True)
        rescaled = {key:center+standard(torch.cat(parts))*scale
                    for key,parts in supplied.items() if key!='baseline'}
        for variant, config in configurations.items():
            name, a = config
            z = (1-a)*raw+a*rescaled[name] if a else raw
            results[variant].append(measure(z,bank,words,(pooling,),novel)[0])
    return {variant:np.array(values) for variant,values in results.items()}


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    data = Inputs()
    trials, tracks, _, annotations, phones = source_trials(data)
    metadata = align_metadata(trials)
    forms = {(s,t):w for group in trials.values() for s,t,w in group}
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            past = read_json(JOINT/held/'comparison.json')
            history = past['protocol']
            if past['selection']!='joint' or (history['input'],history['annotations'],history['phone_files'],
                                             history['participants'])!=(data.fingerprint,annotations,phones,data.roster):
                raise ValueError(f'{held}: comparison input changed')
            main = ARCHITECTURE/held/'compact_after_finetuning'/'rank16.pt'
            late = ADAPTER/held/f'{history["adapter"]}.pt'
            if sha(main)!=history['weights'] or sha(late)!=history['adapter_weights']:
                raise ValueError(f'{held}: model weights changed')
            protocol = {'source':history,'code':sha(Path(__file__)),'variant_dims':{k:list(v) for k,v in PROJECTIONS.items()},
                        'weights':list(MIX),'samples_per_window':SAMPLES_PER_WINDOW,'fit_windows':FIT_WINDOWS,'seed':SEED}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                previous = read_json(path)
                if previous['protocol']!=protocol or previous['basis_sha256']!=sha(work/'projection.pt'):
                    raise ValueError(f'{held}: different acoustic projection already exists')
                continue
            fold = ContentFold(data,held,trials,tracks)
            fold.device = device
            saved = torch.load(main,map_location='cpu',weights_only=True)
            fold.median,fold.scale,fold.y_mean,fold.y_scale = (saved['normalization'][key].numpy() for key in NORMALIZATION)
            existing = torch.load(late,map_location='cpu',weights_only=True)
            adapter = TemporalAdapter(existing['dilations'])
            adapter.load_state_dict(existing['adapter'])
            model = ModifiedBrainMagick(fold,saved['model'],adapter).to(device).requires_grad_(False).eval()
            mean,bases,variance = fit_bases(fold)
            projection_path = work/'projection.pt'
            save_checkpoint(projection_path,{'mean':mean,'bases':bases,'protocol':protocol})
            mean,bases = mean.to(device),{k:v.to(device) for k,v in bases.items()}
            lookup = {'baseline':('baseline',0.),**{f'{mode}_{alpha}':(mode,alpha)
                                                 for mode in PROJECTIONS for alpha in MIX}}
            people = [data.roster.index(p) for p in history['validation_people']]
            folds = []
            pooling = Rule(**history['pooling'])
            for story in fold.split_counts:
                entries = [(s,t,forms[s,t]) for s,t in fold.validation if s==story]
                bank = ProjectedBank(fold,entries,metadata,mean,bases)
                folds.append(compare(fold,model,bank,people,pooling,lookup))
                del bank
            values = {name:np.mean([d[name].mean(0) for d in folds],axis=0) for name in lookup}
            select = {'baseline':lookup['baseline']}
            for mode in PROJECTIONS:
                choices = [key for key, config in lookup.items() if config[0] in ('baseline',mode)]
                chosen = max(choices,key=lambda v:round(float(values[v].mean()),10))
                select[mode] = lookup[chosen]
            chosen = max(lookup,key=lambda v:round(float(values[v].mean()),10))
            select['audio_choice'] = lookup[chosen]
            print(f'{held}: projection scores {100*values["baseline"]} → {100*values[chosen]}, using {lookup[chosen]}',
                  flush=True)
            unique = set(select.values())
            active = {k:v for k,v in bases.items() if any(name==k for name,_ in unique)}
            bank = ProjectedBank(fold,fold.test,metadata,mean,active)
            seen = {forms[r] for r in fold.train}
            novel = np.array([w not in seen for _,_,w in fold.test])
            needed = {str(i):spec for i,spec in enumerate(dict.fromkeys(select.values()))}
            identified = {v:k for k,v in needed.items()}
            got = compare(fold,model,bank,range(len(data.roster)),pooling,needed,novel)
            actual = {k:got[identified[v]] for k,v in select.items()}
            reference = np.array([[past['test']['joint'][p][k] for k in METRICS] for p in data.roster])
            if not np.allclose(actual['baseline'],reference,atol=1e-6,rtol=0):
                raise ValueError(f'{held}: current model did not reproduce for projection comparison')
            division = {k:{p:dict(zip(METRICS,map(float,row),strict=True))
                           for p,row in zip(data.roster,scores,strict=True)} for k,scores in actual.items()}
            publish_json(path,{'protocol':protocol,'basis_sha256':sha(projection_path),
                               'rules':select,'test':division,'validation':{k:v.tolist() for k,v in values.items()},
                               'train_variance':variance,'test_windows':len(fold.test)})
            print(f'{held}: acoustic projection test',
                  {k:(100*v.mean(0)[:2]).round(3).tolist() for k,v in actual.items()},flush=True)
            del bank,model
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',choices=STORIES,nargs='+',default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
