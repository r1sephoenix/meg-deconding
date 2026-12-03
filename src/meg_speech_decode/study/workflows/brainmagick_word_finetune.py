"""Continue a frozen BrainMagick checkpoint with or without a word-level loss."""

from study_paths import clear_device_cache

import argparse
import fcntl
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_content import OUT as BASE, ContentFold, PhoneBrainEncoder, source_trials
from brainmagick_mps import (BATCH, PRE, RATE, ROOT, SHIFT, WIN, Inputs, cpu_weights,
                             publish_json, read_json, run_lock_path, save_checkpoint, scores)
from gpu_backend import requested_device
from linguistic_brainmagick_probe import checkpoint
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha
from retest_retrieval import Retrieval


OUT = ROOT/'brainmagick_word_finetune'
SEED = 281128
EPOCHS = 2
STEPS = 80
LR = 8e-5
WORD_WEIGHT = .45
WORD_FRAMES = round(.60*RATE)
VALIDATION_PEOPLE = 10
MODES = ('matched_audio', 'word_focused')
FIELDS = ('words_balanced_top1','words_balanced_top10','segments_top1','segments_top10',
          'new_words_top1','new_words_top10','isolated_words_top1','isolated_words_top10')


def word_group_loss(z, audio, labels):
    # Same surface form can be supported by any occurrence in the batch.
    # A fixed window prevents target duration from defining the MEG feature.
    local = slice(PRE, PRE+WORD_FRAMES)
    zz = F.normalize(z[:,:,local].flatten(1),dim=1)
    sound = F.normalize(audio[:,:,local].flatten(1),dim=1)
    logits = (zz @ sound.T) / .10
    positives = labels[:,None] == labels[None,:]
    evidence = logits.masked_fill(~positives, float('-inf')).logsumexp(1)
    return (logits.logsumexp(1)-evidence).mean()


class WordFold(ContentFold):
    def loss(self, model, entries, indices):
        brain, audio = self.x(entries, indices), self.y(entries)
        people = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        encoded = model.encode(brain, people)
        prediction = model.output(encoded)
        pair = torch.arange(len(brain), device=self.device)
        target = self.phone_ids[entries[0]]
        if len(target) != WIN-SHIFT:
            raise ValueError('Aligned phoneme frames have the wrong length')
        ids = torch.as_tensor(np.stack([self.phone_ids[e] for e in entries]),device=self.device)
        flags = torch.as_tensor(np.stack([self.targets[e][1] for e in entries]),dtype=torch.float32,device=self.device)
        shared = F.cross_entropy(scores(prediction,audio),pair) + model.phone_loss(encoded,ids,flags)
        if self.mode == 'matched_audio':
            return shared
        label = torch.as_tensor([self.form_index[e] for e in entries],device=self.device)
        return shared + WORD_WEIGHT * word_group_loss(prediction,audio,label)


def bank_for(fold, entries):
    device = fold.device
    target = np.unique([row[2] for row in entries],return_inverse=True)[1]
    labels = torch.from_numpy(target).to(device)
    size = int(target.max())+1
    if size < 10:
        raise ValueError('A word bank needs ten distinguishable words')
    indicator = F.one_hot(labels,num_classes=size).float()
    weights = 1.0/np.bincount(target)[target]
    weights /= weights.sum()
    rows = [(s,j) for s,j,_ in entries]
    candidate = torch.empty((len(rows),1024*(WIN-SHIFT)),device=device)
    for start in range(0,len(rows),128):
        group = rows[start:start+128]
        candidate[start:start+len(group)] = F.normalize(fold.y(group).flatten(1),dim=1)
    return rows, labels, indicator, weights, candidate


def compare_top(scores_, labels, indicator, device, context_mask=None):
    if context_mask is not None:
        scores_ = scores_.masked_fill(~context_mask,float('-inf'))
    word_order = (scores_.softmax(1) @ indicator).argsort(1,descending=True)[:,:10]
    true = (word_order == labels[:,None])
    return np.stack([true[:,0].cpu().numpy(),true.any(1).cpu().numpy()])


@torch.inference_mode()
def validate(model, fold, valid, people):
    model.eval()
    rows, labels, indicator, weight, bank = valid
    person_means = []
    for person in people:
        scores_ = []
        for start in range(0,len(rows),BATCH):
            group = rows[start:start+BATCH]
            indexes = np.full(len(group),person,dtype=int)
            selected = torch.as_tensor(indexes,device=fold.device)
            y = model(fold.x(group,indexes),selected).flatten(1)
            scores_.append(y @ bank.T)
        outcomes = compare_top(torch.cat(scores_),labels,indicator,fold.device)
        person_means.append(outcomes @ weight)
    values = np.mean(person_means,axis=0)
    return {'top1':float(values[0]),'top10':float(values[1]),'selection_score':float(values.mean())}


@torch.inference_mode()
def evaluate(fold, reader, model, forms):
    device=reader.device
    seen = {forms[e] for e in fold.train}
    words = [word for _,_,word in fold.test]
    target = reader.words.cpu().numpy()
    weights = 1.0/np.bincount(target)[target]
    weights /= weights.sum()
    novel = np.array([w not in seen for w in words])
    if not novel.any():
        raise ValueError('Cannot evaluate unseen word forms')
    nov_w = weights[novel]/weights[novel].sum()
    ix = np.arange(len(reader.starts))
    matrix = abs(reader.starts[:,None]-reader.starts[None,:]) >= WIN
    np.fill_diagonal(matrix,True)
    context_mask = torch.as_tensor(matrix,device=device)
    reader.model = model.eval()
    people = {}
    for p, name in enumerate(fold.inputs.roster):
        out = reader.scores(p,ix)
        raw = compare_top(out,reader.words,reader.indicator,device)
        isolated = compare_top(out,reader.words,reader.indicator,device,context_mask)
        rank = out.argsort(1,descending=True)[:,:10] == torch.arange(len(ix),device=device)[:,None]
        segments = [rank[:,0].float().mean().item(),rank.any(1).float().mean().item()]
        vals = [*(raw@weights),*segments,*(raw[:,novel]@nov_w),*(isolated@weights)]
        people[name] = dict(zip(FIELDS,map(float,vals),strict=True))
    return {'people':people,'test_windows':len(ix),'novel_forms':len(np.unique(target[novel])),
            'min_nonoverlap_candidates':int(matrix.sum(1).min())}


def initial(fold,path,device):
    saved = torch.load(path,map_location='cpu',weights_only=True)
    if (saved['held']!=fold.held or saved['subjects']!=fold.inputs.roster or saved['channels']!=fold.inputs.channels
            or saved['phone_symbols']!=fold.phone_symbols.tolist()):
        raise ValueError(f'{fold.held}: original checkpoint and training split disagree')
    fold.device=device
    fold.median,fold.scale = [saved[k].numpy() for k in ('input_median','input_iqr')]
    fold.y_mean,fold.y_scale = [saved[k].numpy() for k in ('output_mean','output_scale')]
    model = PhoneBrainEncoder(fold.inputs,len(fold.phone_symbols)).to(device)
    model.load_state_dict(saved['model'])
    return model,saved


def train_variant(fold, model, initial_weights, bank, people, zero, protocol, mode):
    work=OUT/fold.held/mode
    work.mkdir(parents=True,exist_ok=True)
    resume=work/'resume.pt'
    fit=work/'training.json'
    selected=work/'best.pt'
    if fit.exists():
        info=read_json(fit)
        if info['protocol']!=protocol or info['weights_sha256']!=sha(selected):
            raise ValueError(f'Incompatible fitted model in {work}')
        return info,selected
    fold.mode=mode
    fold.rng=np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    model.load_state_dict(initial_weights)
    optimizer=torch.optim.Adam(model.parameters(),lr=LR,foreach=False)
    history=[zero]
    best={'metrics':zero,'model':cpu_weights(model)}
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['protocol']!=protocol:
            raise ValueError(f'Incompatible checkpoint in {resume}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        fold.rng.bit_generator.state=state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])
        history,best=state['history'],state['best']
    for epoch in range(len(history),EPOCHS+1):
        tick=perf_counter()
        loss=fold.train_epoch(model,optimizer,epoch,STEPS)
        measured={'epoch':epoch,**validate(model,fold,bank,people),'training_loss':loss}
        history.append(measured)
        if measured['selection_score']>best['metrics']['selection_score']:
            best={'metrics':measured,'model':cpu_weights(model)}
        save_checkpoint(resume,{'protocol':protocol,'model':cpu_weights(model),'optimizer':optimizer.state_dict(),
                                'numpy_rng':fold.rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
                                'history':history,'best':best})
        print(f'{fold.held}/{mode}: cycle {epoch}/{EPOCHS}, word validation '
              f'{100*measured["top1"]:.2f}% / {100*measured["top10"]:.2f}%, {perf_counter()-tick:.1f}s',flush=True)
    save_checkpoint(selected,{'protocol':protocol,'model':best['model'],'epoch':best['metrics']['epoch'],
                              'held':fold.held,'subjects':fold.inputs.roster,'channels':fold.inputs.channels,
                              'phone_symbols':fold.phone_symbols.tolist(),
                              'input_median':torch.from_numpy(fold.median),'input_iqr':torch.from_numpy(fold.scale),
                              'output_mean':torch.from_numpy(fold.y_mean),'output_scale':torch.from_numpy(fold.y_scale)})
    result={'protocol':protocol,'history':history,'selected_epoch':best['metrics']['epoch'],'weights_sha256':sha(selected)}
    publish_json(fit,result)
    return result,selected


def run(stories):
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    inputs=Inputs()
    trials,tracks,_,annotation_hash,phone_hash=source_trials(inputs)
    baseline=read_json(BASE/'dataset.json')
    if baseline['protocol']['inputs']!=inputs.fingerprint or baseline['test_trials']!={s:[list(v) for v in trials[s]] for s in STORIES}:
        raise ValueError('Training and test windows must equal the fitted BrainMagick study')
    forms={(s,i):word for rows in trials.values() for s,i,word in rows}
    word_ids={word:i for i,word in enumerate(sorted(set(forms.values())))}
    device=requested_device('mps')
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            fold=WordFold(inputs,held,trials,tracks)
            fold.form_index={v:word_ids[forms[v]] for v in fold.train}
            fold.phone_ids={entry:truth[0] for entry,truth in fold.targets.items()}
            ref=checkpoint(held)
            model,saved=initial(fold,ref,device)
            person_idx=np.sort(np.random.default_rng(SEED).choice(len(inputs.roster),VALIDATION_PEOPLE,replace=False))
            plan={'held':held,'inputs':inputs.fingerprint,'annotations_sha256':annotation_hash,
                  'phonemes_sha256':phone_hash,'baseline_weights_sha256':sha(ref),'seed':SEED,'epochs':EPOCHS,
                  'updates_per_epoch':STEPS,'lr':LR,'batch':BATCH,'word_weight':WORD_WEIGHT,'word_frames':WORD_FRAMES,
                  'validation_people':[inputs.roster[int(p)] for p in person_idx],'participants':inputs.roster,
                  'code_sha256':sha(Path(__file__))}
            path=OUT/held/'comparison.json'
            if path.exists():
                previous=read_json(path)
                if previous['protocol']!=plan or any(previous[m]['training']['weights_sha256']!=sha(OUT/held/m/'best.pt') for m in MODES):
                    raise ValueError(f'Existing comparison uses different inputs in {held}')
                continue
            valid=bank_for(fold,[(s,i,forms[s,i]) for s,i in fold.validation])
            zero={'epoch':0,**validate(model,fold,valid,person_idx)}
            print(f'{held}: baseline validation {100*zero["top1"]:.2f}% / {100*zero["top10"]:.2f}%',flush=True)
            result={'protocol':plan}
            fitted={}
            for mode in MODES:
                fitted[mode]=train_variant(fold,model,saved['model'],valid,person_idx,zero,{**plan,'mode':mode},mode)
            del valid
            clear_device_cache()
            reader=Retrieval(fold,device,ref)
            prior=read_json(BASE/held/'content_phones'/'report.json')['test']['people']
            result['initial']=evaluate(fold,reader,reader.model,forms)
            for p in inputs.roster:
                for k in FIELDS[:4]:
                    if not np.isclose(prior[p][k],result['initial']['people'][p][k],rtol=0,atol=1e-6):
                        raise ValueError(f'The original BrainMagick scores did not reproduce in {held}/{k}')
            for mode,(info,weights) in fitted.items():
                model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['model'])
                result[mode]={'training':info,
                              'test':result['initial'] if info['selected_epoch']==0 else evaluate(fold,reader,model,forms)}
                print(f'{held}/{mode}: selected cycle {info["selected_epoch"]}',flush=True)
            publish_json(path,result)
            del reader,model,saved
            clear_device_cache()
    print('Completed paired BrainMagick fine-tuning',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
