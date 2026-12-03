"""Extract the fitted spatial weights and perturb timed MEG intervals in BrainMagick."""

from study_paths import clear_device_cache

import fcntl
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr
import torch

from brainmagick_content import OUT as FITTED, ContentFold, source_trials
from brainmagick_mps import BATCH, PRE, RATE, SHIFT, Inputs, publish_json, read_json, run_lock_path
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, OUT, STORIES, corpus
from retest_phone_qc import sha
from retest_retrieval import Retrieval


INTERVALS=((-240,-40),(0,200),(200,400),(400,600),(800,1000))
QUERIES=96
CONDITION='content_phones'
SEED=291126


def checkpoint(s):
    work=FITTED/s/CONDITION
    report=read_json(work/'report.json')
    path=work/'best.pt'
    if sha(path)!=report['weights_sha256']:
        raise ValueError(f'Unexpected fitted BrainMagick weights for {s}')
    return path


@torch.inference_mode()
def attention():
    channels,positions=None,None
    distributions,description,signatures={},{},{}
    for s in STORIES:
        path=checkpoint(s)
        data=torch.load(path,map_location='cpu',weights_only=True)
        state=data['model']
        distribution=(state['merge']@state['basis'].T).softmax(1).numpy()
        if not np.allclose(distribution.sum(1),1.,atol=1e-6):
            raise ValueError('Spatial mixing weights are not normalized')
        used,state_xy=data['channels'],state['positions'].numpy()
        if channels is not None and (channels!=used or not np.array_equal(positions,state_xy)):
            raise ValueError('Spatial geometry differs between fitted checkpoints')
        channels,positions=used,state_xy
        mean=distribution.mean(0)*len(channels)
        effective=1./np.square(distribution).sum(1)
        distributions[s]=mean.tolist()
        description[s]={'virtual_channels':distribution.shape[0],
                        'effective_sensor_count_median':float(np.median(effective)),
                        'relative_weights_min_max':[float(mean.min()),float(mean.max())]}
        signatures[s]=sha(path)
    ordering=[float(spearmanr(distributions[a],distributions[b]).statistic) for a,b in combinations(BIRCH_TRAIN,2)]
    publish_json(OUT/'attention.json',{'type':'static_spatial_mixing_softmax','model_configuration':CONDITION,
                                       'channels':channels,'position_xy':positions.tolist(),'by_story':distributions,
                                       'summary':description,'fitted_weights_sha256':signatures,
                                       'rank_correlation_across_training_with_birch':ordering,
                                       'common_mean_with_birch_training':np.mean([distributions[s] for s in BIRCH_TRAIN],axis=0).tolist()})
    print('Spatial weights extracted directly from four saved BrainMagick models',flush=True)


def donors(s,trials,annotations):
    rng=np.random.default_rng(SEED+STORIES.index(s))
    targets=np.sort(rng.choice(len(trials),QUERIES,replace=False))
    lookup={round(w['start']*RATE)-PRE:w for w in annotations if w['lemma'] is not None}
    starts=np.array([row[1] for row in trials])
    durations,lemmas=[],[]
    for _,at,word in trials:
        w=lookup[at]
        if w['word']!=word:
            raise ValueError('Donor alignment differs from the registered test event')
        durations.append(w['end']-w['start'])
        lemmas.append(w['lemma'])
    d,lemmas=np.array(durations),np.array(lemmas)
    other=[]
    for q in targets:
        use=(abs(starts-starts[q])>=5*RATE)&(lemmas!=lemmas[q])
        ids=np.flatnonzero(use)
        similar=ids[np.argsort(abs(d[ids]-d[q]),kind='stable')[:12]]
        other.append(int(rng.choice(similar)))
    other=np.array(other)
    diagnostic={'median_separation_seconds':float(np.median(abs(starts[targets]-starts[other]))/RATE),
                'mean_duration_difference_ms':float(1000*abs(d[targets]-d[other]).mean())}
    return targets,other,diagnostic


@torch.inference_mode()
def test(fold,reader,targets,donors):
    labels=np.array(targets)
    x_start=PRE-SHIFT
    n=round(.2*RATE)
    taper=torch.ones(n,device=reader.device)
    fade=torch.tensor([0.,.25,.75,1.],device=reader.device)
    taper[:4]=fade
    taper[-4:]=fade.flip(0)
    shape=taper[None,None,:]
    maps={'unchanged':None,**{f'{a}:{b}':slice(x_start+round(a*RATE/1000),x_start+round(b*RATE/1000))
                              for a,b in INTERVALS}}
    result={}
    originals=[(fold.held,int(reader.starts[q])) for q in targets]
    replacement=[(fold.held,int(reader.starts[q])) for q in donors]
    for i,participant in enumerate(fold.inputs.roster):
        all_scores={k:[] for k in maps}
        for at in range(0,len(labels),BATCH):
            pick=slice(at,at+BATCH)
            p=np.full(len(originals[pick]),i,dtype=int)
            original=fold.x(originals[pick],p)
            unrelated=fold.x(replacement[pick],p)
            indices=torch.as_tensor(p,device=reader.device)
            for key,window in maps.items():
                batch=original
                if window is not None:
                    batch=original.clone()
                    batch[:,:,window]=original[:,:,window]*(1-shape)+unrelated[:,:,window]*shape
                z=reader.model(batch,indices).flatten(1)
                all_scores[key].append(z@reader.candidates.T)
        result[participant]={k:reader.metrics(torch.cat(values),labels,balanced_words=True) for k,values in all_scores.items()}
        if not i or (i+1)%10==0:
            print(f'{fold.held}: interval replacement checked for {i+1}/{len(fold.inputs.roster)}',flush=True)
    return result


def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    attention()
    annotations,hashes=corpus()
    source=Inputs()
    trials,tracks,_,_,_=source_trials(source)
    saved=read_json(FITTED/'dataset.json')
    if saved['test_trials']!={s:[list(x) for x in trials[s]] for s in STORIES}:
        raise ValueError('Test windows changed since the fitted BrainMagick study')
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        device=requested_device('mps')
        data={}
        for s in BIRCH_TRAIN:
            current=OUT/f'brainmagick_intervals_{s}.json'
            path=checkpoint(s)
            subset,replacements,diagnostic=donors(s,trials[s],annotations[s])
            protocol={'source_signature':source.fingerprint,'weights_sha256':sha(path),'phonemes':hashes,
                      'intervals_ms':[list(t) for t in INTERVALS],'queries':subset.tolist(),'donors':replacements.tolist(),
                      'donor_diagnostics':diagnostic,'count_candidates':len(trials[s])}
            if current.exists():
                data[s]=read_json(current)
                if data[s]['protocol']!=protocol or set(data[s]['participants'])!=set(source.roster):
                    raise ValueError(f'The existing interval-control result is incompatible for {s}')
                continue
            fold=ContentFold(source,s,trials,tracks)
            reader=Retrieval(fold,device,path)
            data[s]={'protocol':protocol,'participants':test(fold,reader,subset,replacements)}
            publish_json(current,data[s])
            del reader
            clear_device_cache()
        publish_json(OUT/'brainmagick_intervals.json',{'stories':data,'participants':source.roster,
                                                     'anchor':'word onset on MEG clock','width_ms':200})
    print('BrainMagick interpretation checks complete',flush=True)


if __name__=='__main__':
    main()
