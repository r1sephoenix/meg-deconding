"""Train BrainMagick on content-word anchors with a paired phoneme-supervision control."""

from study_paths import ANNOTATIONS, clear_device_cache

import argparse
import fcntl
from pathlib import Path
from time import perf_counter
import unicodedata

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_mps import (BATCH, LAG, PRE, RATE, ROOT, SEED, SHIFT, STEPS, WAVS, WIN, BrainEncoder,
                             Fold, Inputs, cpu_weights, publish_json, read_json, run_lock_path,
                             save_checkpoint, scores)
from content_annotations import ARTICULATION, OUT as WORDS, records, word_records, CODES
from followup_fixed import fixed_report
from gpu_backend import requested_device
from retest_retrieval import Retrieval
from word_decode import digest


OUT = ROOT/'brainmagick_content'
EPOCHS = 25
LR, PHONE_WEIGHT, TRAIT_WEIGHT = 3e-4, .35, .15
VALIDATION_FRACTION, GAP = .2, RATE
CONDITIONS = ('content_audio', 'content_phones')


def source_trials(inputs):
    audit = read_json(WORDS/'data_audit.json')
    bank = WORDS/'annotations.npz'
    identity = digest(bank)
    if identity != audit['annotation_bank_sha256']:
        raise ValueError('The prepared list of content words changed after review')
    source = ANNOTATIONS
    trials, tracks, supports, hashes = {}, {}, {}, {}
    with np.load(bank,allow_pickle=False) as marked:
        for story, code in CODES.items():
            path = source/f'{code}_phoneme_alignment_MFA_largelex_metrics.csv'
            signature = digest(path)
            if signature != audit['source_files_sha256'][path.name]:
                raise ValueError(f'Phoneme annotations changed: {path}')
            hashes[story] = signature
            labels = {record[3]: record for record in word_records(records(path),code)}
            selected = []
            for word, token, onset in zip(marked[f'{story}_words'],marked[f'{story}_word_idx'],
                                           marked[f'{story}_time'],strict=True):
                parsed = labels[int(token)]
                if parsed[0] != onset or parsed[2] != word:
                    raise ValueError(f'Content marker and phoneme track differ in {story}/{token}')
                first = round(float(onset)*RATE)-PRE
                if not (0 <= first and first+WIN <= len(inputs.audio[story])):
                    continue
                people = [(p,inputs.window_start(story,first,p)) for p in inputs.roster]
                if any(not 0 <= t <= len(inputs.meg[p,story])-WIN for p,t in people):
                    continue
                selected.append((story,first,str(word)))
                grid = (first+np.arange(WIN-SHIFT))/RATE
                phones = np.full(len(grid),'',dtype='<U8')
                flags = np.zeros((len(grid),len(ARTICULATION)),dtype=np.int8)
                for row in parsed[4]:
                    if row['is_spn']=='True':
                        continue
                    start, stop = float(row['phone_start']), float(row['phone_end'])
                    occupied = (grid >= start-1e-7) & (grid < stop-1e-7)
                    phones[occupied] = unicodedata.normalize('NFC',row['phone']).removesuffix('ː')
                    flags[occupied] = [row[name]=='True' for name in ARTICULATION]
                if (story,first) in tracks:
                    raise ValueError(f'Two content words share an onset sample in {story}')
                tracks[story,first] = phones,flags
            if len(selected)<BATCH:
                raise ValueError(f'Too few full-length content windows in {story}')
            trials[story] = sorted(selected,key=lambda event:event[1])
            supports[story] = {'available':len(marked[f'{story}_words']), 'eligible':len(selected),
                               'words':len({w for _,_,w in selected}),
                               'labeled_phone_frames':sum(int(np.count_nonzero(tracks[s,t][0]!='')) for s,t,_ in selected)}
            print(f'{story}: {supports[story]["eligible"]} valid content windows, '
                  f'{supports[story]["words"]} spoken word forms',flush=True)
    return trials,tracks,supports,identity,hashes


class ContentFold(Fold):
    def __init__(self, inputs, held, trials, tracks):
        self.inputs, self.held = inputs, held
        self.train,self.validation = [],[]
        self.test = trials[held]
        self.split_counts = {}
        for story, events in trials.items():
            if story==held:
                continue
            cut = int((1-VALIDATION_FRACTION)*(events[-1][1]+PRE))
            train = [(s,i) for s,i,_ in events if i+WIN <= cut-GAP]
            check = [(s,i) for s,i,_ in events if i >= cut+GAP]
            if not train or not check:
                raise ValueError(f'Empty inner split for {story} in {held}')
            self.train.extend(train)
            self.validation.extend(check)
            self.split_counts[story] = {'train':len(train),'validation':len(check),'cut_s':cut/RATE}
        if min(len(self.train),len(self.validation))<BATCH:
            raise ValueError(f'Not enough eligible content words in the training split for {held}')
        names = np.unique(np.concatenate([tracks[entry][0] for entry in self.train]))
        self.phone_symbols = names[names!='']
        self.targets = {}
        for entry in self.train:
            text, traits = tracks[entry]
            uid = np.searchsorted(self.phone_symbols,text).clip(0,len(self.phone_symbols)-1)
            self.targets[entry] = np.where(text==self.phone_symbols[uid],uid,-1), traits

    def loss(self, model, entries, indices):
        if not (model.training and isinstance(model,PhoneBrainEncoder)):
            return super().loss(model,entries,indices)
        x, y = self.x(entries,indices), self.y(entries)
        people = torch.as_tensor(indices,dtype=torch.long,device=self.device)
        encoded = model.encode(x,people)
        pairs = torch.arange(len(x),device=self.device)
        audio_loss = F.cross_entropy(scores(model.output(encoded),y),pairs)
        ids, flags = zip(*(self.targets[e] for e in entries),strict=True)
        ids = torch.as_tensor(np.stack(ids),dtype=torch.long,device=self.device)
        flags = torch.as_tensor(np.stack(flags),dtype=torch.float32,device=self.device)
        return audio_loss+model.phone_loss(encoded,ids,flags)


class PhoneBrainEncoder(BrainEncoder):
    def __init__(self, data, n_phones):
        super().__init__(data.xy,len(data.roster))
        self.phone = nn.Conv1d(320,n_phones,1)
        self.traits = nn.Conv1d(320,len(ARTICULATION),1)

    def phone_loss(self, encoded, truth, flags):
        logits = self.phone(encoded).transpose(1,2)
        active = truth>=0
        count = active.sum().clamp_min(1)
        symbols = F.cross_entropy(logits.reshape(-1,logits.shape[-1]),truth.reshape(-1),
                                  ignore_index=-1,reduction='sum')/count
        traits = F.binary_cross_entropy_with_logits(self.traits(encoded).transpose(1,2),flags,reduction='none')
        return PHONE_WEIGHT*symbols + TRAIT_WEIGHT*(traits.mean(2)*active).sum()/count


@torch.inference_mode()
def measure(fold, reader, label):
    query = np.arange(len(reader.starts))
    per_person = {}
    for i, participant in enumerate(fold.inputs.roster):
        per_person[participant] = reader.metrics(reader.scores(i,query),query,balanced_words=True)
        if i==0 or (i+1)%10==0:
            print(f'{fold.held}/{label}: scored {i+1}/{len(fold.inputs.roster)} participants',flush=True)
    mean = {k:float(np.mean([r[k] for r in per_person.values()])) for k in next(iter(per_person.values()))}
    return {'people':per_person,'mean':mean,'candidates':len(query),'word_forms':reader.indicator.shape[1]}


def reference(fold, device, protocol):
    path = OUT/fold.held/'previous_all.json'
    checkpoint, prior, key = fixed_report(fold.inputs,fold.held)
    protocol = {**protocol,'condition':'previous_all','archived_checkpoint':key,
                'archive_selected_validation_epoch':prior['extended']['epoch']}
    if path.exists():
        saved = read_json(path)
        if saved['protocol']!=protocol or len(saved['test']['people'])!=len(fold.inputs.roster):
            raise ValueError(f'Incompatible reference result: {path}')
        return
    reader = Retrieval(fold,device,checkpoint)
    test = measure(fold,reader,'previous_all')
    publish_json(path,{'protocol':protocol,'test':test})
    print(f'{fold.held}/previous_all: complete, {test["mean"]}',flush=True)


def fit(fold, device, condition, protocol, smoke=False):
    torch.manual_seed(SEED)
    fold.initialize(device)
    net = (PhoneBrainEncoder(fold.inputs,len(fold.phone_symbols)) if condition=='content_phones'
           else BrainEncoder(fold.inputs.xy,len(fold.inputs.roster))).to(device)
    torch.manual_seed(SEED)
    optimizer = torch.optim.Adam(net.parameters(),lr=LR,foreach=False)
    protocol = {**protocol,'condition':condition}
    if smoke:
        v = fold.train_epoch(net,optimizer,1,3)
        w = fold.validate(net)
        return {'mode':condition,'loss':v,'validation':w}
    work = OUT/fold.held/condition
    work.mkdir(parents=True,exist_ok=True)
    log_path, resume, weights = work/'report.json',work/'resume.pt',work/'best.pt'
    if log_path.is_file():
        saved = read_json(log_path)
        if (saved['protocol']!=protocol or len(saved['history'])!=EPOCHS or
                saved['weights_sha256']!=digest(weights)):
            raise ValueError(f'Incompatible training result: {log_path}')
        print(f'{fold.held}/{condition}: already complete',flush=True)
        return
    history,best = [],None
    if resume.is_file():
        state = torch.load(resume,map_location='cpu',weights_only=True)
        if state['protocol']!=protocol:
            raise ValueError(f'Incompatible checkpoint: {resume}')
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        fold.rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'])
        history,best = state['history'],state['best']
        check = fold.validate(net)
        if not np.isclose(check,history[-1]['validation_audio'],rtol=1e-5,atol=2e-5):
            raise ValueError(f'Validation changed after restoring {resume}')
        print(f'{fold.held}/{condition}: resume after {len(history)} epochs',flush=True)
    for epoch in range(len(history)+1,EPOCHS+1):
        tick = perf_counter()
        train = fold.train_epoch(net,optimizer,epoch,STEPS)
        val = fold.validate(net)
        history.append({'epoch':epoch,'loss':train,'validation_audio':val,'seconds':perf_counter()-tick})
        if best is None or val<best['validation_audio']:
            best = {'epoch':epoch,'validation_audio':val,'model':cpu_weights(net)}
        save_checkpoint(resume,{'protocol':protocol,'model':cpu_weights(net),'optimizer':optimizer.state_dict(),
                                'numpy_rng':fold.rng.bit_generator.state,'torch_rng':torch.get_rng_state(),
                                'history':history,'best':best})
        print(f'{fold.held}/{condition} epoch {epoch}/{EPOCHS}: audio validation={val:.6f}, '
              f'loss={train:.5f}, {history[-1]["seconds"]:.1f}s',flush=True)
    net.load_state_dict(best['model'])
    reader = Retrieval(fold,device,model=net)
    test = measure(fold,reader,condition)
    save_checkpoint(weights,{'model':best['model'],'protocol':protocol,'held':fold.held,
                             'subjects':fold.inputs.roster,'channels':fold.inputs.channels,
                             'input_median':torch.from_numpy(fold.median),'input_iqr':torch.from_numpy(fold.scale),
                             'output_mean':torch.from_numpy(fold.y_mean),'output_scale':torch.from_numpy(fold.y_scale),
                             'phone_symbols':fold.phone_symbols.tolist() if condition=='content_phones' else []})
    publish_json(log_path,{'protocol':protocol,'history':history,'selected_epoch':best['epoch'],
                           'weights_sha256':digest(weights),'test':test})
    print(f'{fold.held}/{condition}: complete, {test["mean"]}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',choices=WAVS)
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        device = requested_device('mps')
        data = Inputs()
        trials,tracks,supports,annotations,sources = source_trials(data)
        run = {'device':str(device),'inputs':data.fingerprint,'content_sha256':annotations,
               'annotation_sources_sha256':sources,'participants':data.roster,
               'decoder_code':digest(Path(__file__)),'brainmagick_source':digest(Path(__file__).with_name('brainmagick_mps.py')),
               'epochs':EPOCHS,'updates_per_epoch':STEPS,'batch':BATCH,'seed':SEED,'learning_rate':LR,
               'sample_rate':RATE,'window_seconds':WIN/RATE,'pre_word_seconds':PRE/RATE,
               'meg_audio_lag_seconds':LAG,'train_validation_gap_seconds':GAP/RATE,
               'phone_loss_weight':PHONE_WEIGHT,'articulation_loss_weight':TRAIT_WEIGHT}
        if not args.smoke:
            publish_json(OUT/'dataset.json',{'protocol':run,'stories':supports,'test_trials':trials})
        sequence = [args.held] if args.held else ['hedgehog'] if args.smoke else WAVS
        for held in sequence:
            fold = ContentFold(data,held,trials,tracks)
            protocol = {**run,'held_out':held,'splits':fold.split_counts,'test_trials':len(fold.test),
                        'test_word_forms':supports[held]['words']}
            if not args.smoke:
                (OUT/held).mkdir(exist_ok=True)
                reference(fold,device,protocol)
                clear_device_cache()
            for mode in CONDITIONS:
                result = fit(fold,device,mode,protocol,smoke=args.smoke)
                if args.smoke:
                    publish_json(OUT/f'smoke_{held}_{mode}.json',result)
                clear_device_cache()
    print('BrainMagick content smoke complete' if args.smoke else 'All BrainMagick content folds complete',flush=True)


if __name__=='__main__':
    main()
