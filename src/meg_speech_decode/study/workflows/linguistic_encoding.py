"""Out-of-story MEG encoding and matched contrasts at word and phoneme events."""

from study_paths import WORKSPACE

import fcntl
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch

from brainmagick_mps import publish_json, read_json, run_lock_path
from gpu_backend import requested_device
from linguistic_inputs import OUT, RATE, SOURCE, STORIES, corpus, phonetic, signals
from retest_lexical_mtrf import LAGS, acoustic_features, phone_features, r2_for_condition
from retest_phone_qc import sha
from retest_word_timing import augment, fit, split_stats


OFFSETS=np.arange(-8,12)
PRE=(OFFSETS>=-7)&(OFFSETS<-1)
POST=(OFFSETS>=2)&(OFFSETS<8)
MARGIN=int(LAGS.max())


def bundle(rows,lm,wav,n):
    if lm is not None and [w['idx'] for w in rows]!=lm['tokens']:
        raise ValueError(f'Transcript and causal probabilities do not match for {wav}')
    acoustic=acoustic_features(wav,np.arange(n)/RATE)
    tagged=[]
    words=np.zeros((n,9),dtype=np.float32)
    timing=np.zeros((n,4),dtype=np.float32)
    context=np.zeros((n,1),dtype=np.float32)
    if lm is None:
        entries = ((row, 0., 0) for row in rows)
    else:
        entries = zip(rows, lm['surprisal_bits'], lm['subword_counts'], strict=True)
    for w,surprise,tokens in entries:
        onset=int(np.floor(w['start']*RATE))
        if onset<n:
            freq=w['frequency']
            words[onset]+=(1,w['end']-w['start'],len(w['word']),len(w['phones']),freq,
                           freq==0,w['lemma'] is not None,tokens,w['start']*RATE/n)
            if w['lemma'] is not None:
                context[onset,0]+=surprise
        for p in w['rows']:
            if p['is_spn']=='True':
                continue
            begin,end=float(p['phone_start']),float(p['phone_end'])
            tagged.append((begin,end,p['phone'].replace('ʑ','ɕ')))
            i=int(np.floor(begin*RATE))
            k=int(p['phone_position_in_word'])
            if i<n:
                timing[i]+=(1,end-begin,k/(len(w['rows']) or 1),k==1)
    audio_and_timing = (acoustic, phone_features(tagged, n), timing)
    lexical = (words[:, [0, 1, 2, 3, 4, 5, 6, 8]],) if lm is None else (words, context)
    x = np.column_stack((*audio_and_timing, *lexical))
    return x,acoustic[:,-1]


def available(time,n):
    i=round(time*RATE)
    return MARGIN-OFFSETS[0]<=i<n+int(LAGS.min())-OFFSETS[-1]


def phone_event(w,p,prev,envelope,n):
    at,end=float(p['phone_start']),float(p['phone_end'])
    if not available(at,n):
        return None
    start_i=int(np.floor(at*RATE))
    end_i=max(start_i+1,int(np.ceil(end*RATE)))
    k=int(p['phone_position_in_word'])
    lab=phonetic(p['phone'])
    v=np.array([np.log(w['end']-w['start']),k,len(w['rows']),k/len(w['rows']),
                np.log(end-at),w['frequency'],np.mean(envelope[start_i:end_i]),
                np.log2(int(prev['cohort_size'])),at-w['start'],w['end']-at])
    return {'id':w['idx'],'time':at,'label':(lab[0],lab[2]),'value':v}


def assign(cost):
    # A dummy column per row allows an event to remain unmatched.
    dim=cost.shape[1]
    rows,cols=linear_sum_assignment(np.column_stack((cost,np.full((len(cost),len(cost)),50.))))
    selected=cols<dim
    a,b=rows[selected],cols[selected]
    if not np.isfinite(cost[a,b]).all():
        raise ValueError('An invalid contrast match was selected')
    return a,b


def uniqueness(rows,envelope,n):
    cases,control=[],[]
    for w in rows:
        if w['lemma'] is None:
            continue
        for a,b in zip(w['rows'],w['rows'][1:]):
            if a['is_spn']=='True' or b['is_spn']=='True' or int(a['cohort_size'])<=1:
                continue
            yes = float(b['uniqueness_point'])==1. and int(b['cohort_size'])==1
            no = float(b['uniqueness_point'])==0. and int(b['cohort_size'])>1
            if not (yes or no):
                continue
            event=phone_event(w,b,a,envelope,n)
            if event:
                (cases if yes else control).append(event)
    a=np.stack([j['value'] for j in cases]); b=np.stack([j['value'] for j in control])
    scales=np.array([.55,1.5,3,.23,.55,2.5,1.1,2,.22,.32])
    dist=cdist(a/scales,b/scales,'sqeuclidean')
    ta=np.array([v['time'] for v in cases]); tb=np.array([v['time'] for v in control])
    # Exact normalized phoneme (including palatalization), matching within the story.
    labels_a=np.array([str(v['label']) for v in cases]); labels_b=np.array([str(v['label']) for v in control])
    use=(labels_a[:,None]==labels_b)&(abs(ta[:,None]-tb)>=1.)
    for j,cut in ((0,.6),(1,2),(3,.28),(8,.24)):
        use&=abs(a[:,j,None]-b[None,:,j])<=cut
    dist[~use]=np.inf
    # Each comparison word can contribute at most one control phoneme.
    ids=np.array([v['id'] for v in control]); columns=[]; indexes=[]
    for w in sorted(set(ids)):
        pool=np.flatnonzero(ids==w)
        best=pool[dist[:,pool].argmin(1)]
        indexes.append(best); columns.append(dist[np.arange(len(cases)),best])
    ai, wj=assign(np.column_stack(columns))
    bi=np.array(indexes)[wj,ai]
    matches=np.column_stack((ta[ai],tb[bi]))
    check={'eligible_unique_points':len(cases),'eligible_comparison_phonemes':len(control),'pairs':len(matches),
           'phonemes_match_exactly':True,'relative_position_mean_absolute_difference':float(abs(a[ai,3]-b[bi,3]).mean()),
           'prefix_ambiguity_mean_abs_log2_difference':float(abs(a[ai,7]-b[bi,7]).mean()),
           'word_duration_mean_absolute_difference_ms':float(1000*abs(np.exp(a[ai,0])-np.exp(b[bi,0])).mean()),
           'word_duration_means_ms':[float(1000*np.exp(a[ai,0]).mean()),float(1000*np.exp(b[bi,0]).mean())]}
    return matches,check


def context_events(rows,lm,envelope,n):
    tagged=[]
    for w,prob,tokens in zip(rows,lm['surprisal_bits'],lm['subword_counts'],strict=True):
        t=w['start']
        if w['lemma'] is None or not available(t,n) or not w['phones']:
            continue
        lo=round(t*RATE)
        stop=max(lo+1,min(n,round(w['end']*RATE)))
        scale=np.mean(envelope[lo:stop])
        tagged.append((t,w['frequency'],prob,len(w['word']),len(w['phones']),w['end']-t,w['phones'][0][1],scale,tokens))
    values=np.array([row[:6]+row[7:] for row in tagged],dtype=float)
    classes=np.array([row[6] for row in tagged])
    high,low=[],[]
    strata=np.floor(values[:,1]).astype(int)
    for bin in np.unique(strata):
        indices=np.flatnonzero(strata==bin)
        if len(indices)<8:
            continue
        sorted_ = indices[np.argsort(values[indices,2],kind='stable')]
        each=len(indices)//4
        high.extend(sorted_[-each:]); low.extend(sorted_[:each])
    a,b=values[high],values[low]
    checks=[1,3,4,5,6,7]
    scales=np.array([.46,2.,2.,.20,1.25,1.])
    cost=cdist(a[:,checks]/scales,b[:,checks]/scales,'sqeuclidean')
    eligible=abs(a[:,1,None]-b[None,:,1])<=.50
    eligible&=abs(a[:,0,None]-b[None,:,0])>=1.
    eligible&=abs(a[:,3,None]-b[None,:,3])<=2
    eligible&=a[:,2,None]-b[None,:,2]>=2.
    cost+=1.5*(classes[high,None]!=classes[None,low])
    cost[~eligible]=np.inf
    ai,bi=assign(cost)
    matches=np.column_stack((a[ai,0],b[bi,0]))
    check={'high_candidates':len(high),'low_candidates':len(low),'pairs':len(matches),
           'frequency_balance_max_log2':float(abs(a[ai,1]-b[bi,1]).max()),
           'frequency_balance_mean_absolute_log2':float(abs(a[ai,1]-b[bi,1]).mean()),
           'word_length_mean_absolute_difference':float(abs(a[ai,3]-b[bi,3]).mean()),
           'bits_high_and_low':[float(a[ai,2].mean()),float(b[bi,2].mean())],
           'matched_exact_initial_phone_manner_fraction':float((classes[np.array(high)[ai]]==classes[np.array(low)[bi]]).mean())}
    return matches,check


def moments(features,y,device):
    keep=np.arange(MARGIN,len(y)+int(LAGS.min()))
    z=torch.as_tensor(features[keep[:,None]-LAGS].reshape(len(keep),-1),device=device)
    x=augment(z)
    response=torch.as_tensor(np.asarray(y[MARGIN:len(y)+int(LAGS.min())]),device=device)
    square=response.square().sum(0)
    variance=square-response.sum(0).square()/len(keep)
    gram,cross=x.T@x,x.T@response
    cols=np.r_[np.flatnonzero(np.tile(np.arange(features.shape[1])<features.shape[1]-1,len(LAGS))),x.shape[1]-1]
    columns=torch.as_tensor(cols,device=device)
    return x[:,columns], (gram[columns][:,columns],cross[columns],square,variance),(gram,cross,square,variance)


def averaged_differences(matches,raw,design,device):
    indices=np.rint(np.asarray(matches)*RATE).astype(int)
    iq=indices[:,:,None]+OFFSETS
    # Both columns have the same number of events and identical available time support.
    def mean_delta(matrix,shift):
        left=matrix[iq[:,0]-shift].mean(0)
        right=matrix[iq[:,1]-shift].mean(0)
        return left-right
    return (torch.as_tensor(mean_delta(raw,0),device=device),
            mean_delta(design,MARGIN))


def project(data,control,chosen,counts,people,channels):
    # Every residual used to estimate the spatial direction is cross-fitted entirely within the training stories.
    stats={s:control[s][:2] for s in STORIES}
    result={}
    for held in STORIES:
        train=tuple(s for s in STORIES if s!=held)
        alpha=chosen[held]['alpha']
        models={s:fit(split_stats(stats,tuple(w for w in train if w!=s)),alpha) for s in train}
        model=fit(split_stats(stats,train),alpha)
        scale=(sum(control[s][-1] for s in train)/sum(counts[s] for s in train)).clamp_min(1e-12).sqrt().reshape(len(people),channels)
        output={}
        for name,values in data.items():
            others=[(values[s][0]-values[s][1]@models[s]).reshape(len(OFFSETS),len(people),channels) for s in train]
            direction=torch.stack([a[POST].mean(0) for a in others]).mean(0)/scale
            direction=direction/direction.norm(dim=1,keepdim=True).clamp_min(1e-12)
            hold=(values[held][0]-values[held][1]@model).reshape(len(OFFSETS),len(people),channels)/scale
            points=(hold*direction).sum(2)/(channels**.5)
            output[name]={'profile':points.T.cpu().tolist(),'pre':points[PRE].mean(0).cpu().tolist(),
                          'post':points[POST].mean(0).cpu().tolist(),
                          'post_minus_pre':(points[POST].mean(0)-points[PRE].mean(0)).cpu().tolist()}
        result[held]=output
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    corpus_rows,hashes=corpus()
    y,people,channels=signals()
    lm=read_json(OUT/'surprisal.json')
    if lm['phoneme_sources']!=hashes or lm['direction']!='past_only':
        raise ValueError('Context predictor disagrees with the annotated recordings')
    frames,pairs,quality={}, {}, {}
    audio_audit=read_json((WORKSPACE / 'retests')/'phone_boundary_check_anchored.json')['stories']
    for s in STORIES:
        if sha(SOURCE[s])!=audio_audit[s]['source_audio_sha256']:
            raise ValueError(f'Source audio changed for {s}')
        frames[s],env=bundle(corpus_rows[s],lm['stories'][s],SOURCE[s],len(y[s]))
        u,uq=uniqueness(corpus_rows[s],env,len(y[s]))
        c,cq=context_events(corpus_rows[s],lm['stories'][s],env,len(y[s]))
        if min(len(u),len(c))<25:
            raise ValueError(f'Insufficient independent matched events for {s}')
        pairs[s]={'uniqueness':u,'context':c}
        quality[s]={'uniqueness':uq,'context':cq}
        print(f'{s}: {len(u)} uniqueness pairs, {len(c)} contextual pairs',flush=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        device=requested_device('mps')
        statistics,control,comparisons,counts={}, {}, {'uniqueness':{},'context':{}}, {}
        for s in STORIES:
            layout,control[s],statistics[s]=moments(frames[s],y[s],device)
            counts[s]=len(layout)
            for tag,match in pairs[s].items():
                comparisons[tag][s]=averaged_differences(match,y[s],layout,device)
            print(f'{s}: acoustic and linguistic model inputs prepared',flush=True)
        base,full={},{}
        r2_for_condition(control,len(people),base.__setitem__)
        r2_for_condition(statistics,len(people),full.__setitem__)
        details=project(comparisons,control,base,counts,people,len(channels))
        for s in STORIES:
            result=details[s]
            result['mtrf']={'control':base[s],'context':full[s],
                            'delta_r2':np.subtract(full[s]['r2'],base[s]['r2']).tolist()}
            print(f'{s}: conditional mTRF gain {100*np.mean(result["mtrf"]["delta_r2"]):+.5f} percentage points',flush=True)
        publish_json(OUT/'encoding.json',{'participants':people,'sources':hashes,'quality':quality,'stories':details,
                                         'time_ms':(OFFSETS*1000/RATE).tolist(),
                                         'pre_ms':[-280,-40],'post_ms':[80,320],
                                         'lags_ms':(LAGS*1000/RATE).tolist(),'context_model':lm['model'],
                                         'context_revision':lm['revision'],'pair_anchors_seconds':{
                                             s:{tag:q.tolist() for tag,q in by_type.items()} for s,by_type in pairs.items()}})


if __name__=='__main__':
    main()
