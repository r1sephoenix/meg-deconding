"""Compute matched retrieval scores for BrainMagick models on fixed story splits."""

from study_paths import WORKSPACE, clear_device_cache

import argparse
import fcntl
from pathlib import Path

import numpy as np
import torch

from brainmagick_audio_projection import OUT as ACOUSTICS
from brainmagick_compact_phonetics import CompactReadout, EvaluationBank, OUT as PHONETICS, compact
from brainmagick_compact_subject import CompactBrainEncoder, OUT as ARCHITECTURE, fitted_checkpoint
from brainmagick_content import ContentFold, OUT as CONTENT, source_trials
from brainmagick_dual_window import align_metadata, standard
from brainmagick_mps import BATCH, ROOT, Inputs, publish_json, read_json, run_lock_path
from brainmagick_spacetime import ModifiedBrainMagick
from brainmagick_temporal_adapter import NORMALIZATION, OUT as ADAPTER, TemporalAdapter
from brainmagick_word_finetune import MODES, OUT as FINETUNE
from brainmagick_word_ranking import Rule
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha


OUT = ROOT/'brainmagick_retrieval_refinement'
CACHE = WORKSPACE / 'cache/meg_retrieval_refinement'
MODELS = ('current', 'different_task', 'before_tuning', 'audio_only')
SEED, DECOYS = 281130, 96


def load_current(fold):
    held = fold.held
    run = read_json(PHONETICS/held/'comparison.json')
    acoustic = read_json(ACOUSTICS/held/'comparison.json')
    spec = run['protocol']
    ref = spec['source']
    chosen = run['best']['full']
    adjustment = run['selected'][chosen]
    core_path = ARCHITECTURE/held/'compact_after_finetuning'/'rank16.pt'
    adapter_path = ADAPTER/held/f'{ref["adapter"]}.pt'
    basis_path = ACOUSTICS/held/'projection.pt'
    checkpoint = PHONETICS/held/f'{chosen}.pt'
    expected = {core_path:ref['weights'],adapter_path:ref['adapter_weights'],basis_path:spec['basis']}
    if adjustment['epoch']:
        expected[checkpoint] = adjustment['sha256']
    if any(sha(path)!=sig for path,sig in expected.items()):
        raise ValueError(f'{held}: source checkpoint provenance changed')
    fixed_projection, alpha = acoustic['rules']['audio_choice']
    if (ref != acoustic['protocol']['source'] or ref['participants'] != fold.inputs.roster
            or ref['input'] != fold.inputs.fingerprint or fixed_projection != 'audio128_equalized'
            or alpha != spec['blend']):
        raise ValueError(f'{held}: saved acoustic and phonetic protocols disagree')
    core = torch.load(core_path,map_location='cpu',weights_only=True)
    norms = core['normalization']
    fold.median,fold.scale,fold.y_mean,fold.y_scale = (norms[key].numpy() for key in NORMALIZATION)
    weights = torch.load(adapter_path,map_location='cpu',weights_only=True)
    addon = TemporalAdapter(weights['dilations'])
    addon.load_state_dict(weights['adapter'])
    main = ModifiedBrainMagick(fold,core['model'],addon).to(fold.device).eval().requires_grad_(False)
    head = CompactReadout().to(fold.device).eval()
    if adjustment['epoch']:
        saved = torch.load(checkpoint,map_location='cpu',weights_only=True)
        head.load_state_dict(saved['head'])
    head.requires_grad_(False)
    projected = torch.load(basis_path,map_location='cpu',weights_only=True)
    mean = projected['mean'].to(fold.device)
    basis = projected['bases'][fixed_projection].to(fold.device)
    return main, head, mean, basis, alpha, adjustment['weight'], Rule(**ref['pooling']), norms, run


def load_alternatives(fold, normalization):
    held = fold.held
    _, mode = fitted_checkpoint(held)
    other = next(key for key in MODES if key!=mode)
    tuned = FINETUNE/held/other
    content = CONTENT/held
    paths = ((tuned/'best.pt',read_json(tuned/'training.json')['weights_sha256']),
             *[(content/c/'best.pt',read_json(content/c/'report.json')['weights_sha256'])
               for c in ('content_phones','content_audio')])
    out, sigs = {}, {}
    for name,(path,expected) in zip(MODELS[1:],paths,strict=True):
        if sha(path)!=expected:
            raise ValueError(f'{held}/{name}: alternate expert changed')
        boxed = torch.load(path,map_location='cpu',weights_only=True)
        if (boxed['held']!=held or boxed['channels']!=fold.inputs.channels
                or boxed['subjects']!=fold.inputs.roster
                or any(not torch.equal(boxed[k],normalization[k]) for k in NORMALIZATION)):
            raise ValueError(f'{held}/{name}: incompatible expert normalization')
        out[name] = CompactBrainEncoder(fold.inputs,boxed['model']).to(fold.device).eval().requires_grad_(False)
        sigs[name] = expected
    return out,sigs


@torch.inference_mode()
def scores_for(fold, nets, heads, bank, rows, index):
    parts = {mode:([],[],[]) for mode in nets}
    for start in range(0,len(rows),BATCH):
        group = rows[start:start+BATCH]
        people = np.full(len(group),index,dtype=np.int64)
        x = fold.x(group,people)
        p = torch.as_tensor(people,device=fold.device)
        for mode,net in nets.items():
            y = net(x,p)
            q = compact(y,bank.mean,bank.basis)
            main, fixed, learned = parts[mode]
            main.append(y.flatten(1) @ bank.audio.T)
            fixed.append(q.flatten(1) @ bank.compact_audio.T)
            if mode in heads:
                head, weight = heads[mode]
                learned.append(head(q).flatten(1) @ bank.compact_audio.T)
    all_scores = {}
    for mode,(wide,small,changed) in parts.items():
        base = torch.cat(wide)
        fixed = standard(torch.cat(small))
        center, spread = base.mean(1,keepdim=True), base.std(1,keepdim=True)
        z = (1-bank.alpha)*base+bank.alpha*(center+fixed*spread)
        if changed:
            z = z+heads[mode][1]*(bank.alpha*spread*(standard(torch.cat(changed))-fixed))
        all_scores[mode] = z
    return all_scores


def reference_features(raw):
    scaled = standard(raw)
    q = max(1,int(.125*len(raw)))
    return torch.stack((scaled.mean(0),scaled.topk(q,dim=0).values.mean(0),
                        scaled.std(0,unbiased=False)))


def prepare_split(fold, stories, entries, indexes, nets, heads, metadata, bank_spec, references, forms, expected):
    mean,basis,alpha,pooling = bank_spec
    bank = EvaluationBank(fold,entries,metadata,mean,basis,alpha,pooling)
    lookup = np.random.default_rng(SEED).permutation(len(entries))
    inverse = np.argsort(lookup)
    scores, background = [], []
    seen = {forms[r] for r in fold.train}
    novel = np.array([w not in seen for _,_,w in entries])
    for order, index in enumerate(indexes,1):
        s = scores_for(fold,nets,heads,bank,bank.rows,index)
        r = scores_for(fold,{'current':nets['current']},heads,bank,references,index)['current']
        if expected is not None:
            label = fold.inputs.roster[index]
            measured = bank.quality(s['current'],novel)
            wanted = np.array([expected[label][k] for k in ('top1','top10','similar_top1','novel_top10','random16_top1')])
            if not np.allclose(measured,wanted,atol=1e-6,rtol=0):
                raise ValueError(f'{fold.held}/{label}: strongest current model did not reproduce')
        scores.append(torch.stack([s[k][:,lookup] for k in MODELS]).cpu().numpy())
        background.append(reference_features(r)[:,lookup].cpu().numpy())
        if len(indexes)>10 and order%10==0:
            print(f'{fold.held}: cached score matrices for {order}/{len(indexes)} listeners',flush=True)
    return {'scores':np.stack(scores),'background':np.stack(background),'labels':bank.labels.cpu().numpy()[lookup],
            'truth':inverse,'hard':inverse[bank.hard],'random':inverse[bank.control.cpu().numpy()],
            'novel':novel,'weights':bank.weights,'people':np.asarray(indexes)}


def reference_rows(fold, excluded):
    rng = np.random.default_rng(SEED)
    stories = [s for s in fold.split_counts if s!=excluded]
    collection = []
    for story in stories:
        entries = [row for row in fold.train if row[0]==story]
        collection.extend(entries[i] for i in rng.choice(len(entries),DECOYS//len(stories),replace=False))
    return collection


def write_cache(path,record):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream,**record)
    temporary.replace(path)


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotations,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    forms = {(s,t):word for part in trials.values() for s,t,word in part}
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            fold = ContentFold(inputs,held,trials,tracks)
            fold.device = device
            core,head,mean,basis,alpha,weight,pooling,norms,known = load_current(fold)
            source = known['protocol']['source']
            if source['annotations']!=annotations or source['phone_files']!=phones:
                raise ValueError(f'{held}: source phoneme or word annotations changed')
            others, sig = load_alternatives(fold,norms)
            models = {'current':core,**others}
            heads = {'current':(head,weight)}
            signature = {'source':known['protocol'],'readout':known['selected'][known['best']['full']],
                         'experts':sig,'code':sha(Path(__file__)),'decoys':DECOYS,'models':list(MODELS),'seed':SEED}
            path = OUT/held
            path.mkdir(exist_ok=True)
            marker = path/'cache.json'
            plan = CACHE/f'{held}-{signature["code"][:12]}'
            plan.mkdir(exist_ok=True)
            if marker.exists():
                old = read_json(marker)
                if old['protocol']!=signature:
                    raise ValueError(f'{held}: incompatible cached scores')
                if all(Path(x).exists() and sha(Path(x))==old['cache_sha256'][k] for k,x in old['files'].items()):
                    continue
            values = [inputs.roster.index(p) for p in source['validation_people']]
            todo = {story:([(s,t,forms[s,t]) for s,t in fold.validation if s==story],values,None)
                    for story in fold.split_counts}
            todo['test'] = (fold.test,list(range(len(inputs.roster))),known['test'][known['best']['full']])
            files,digests = {},{}
            for key,(entries,people,expected) in todo.items():
                excluded = held if key=='test' else key
                references = reference_rows(fold,excluded)
                print(f'{held}: extracting {key}, {len(entries)} words, {len(people)} listeners',flush=True)
                tensors = prepare_split(fold,stories,entries,people,models,heads,metadata,
                                        (mean,basis,alpha,pooling),references,forms,expected)
                file = plan/f'{key}.npz'
                write_cache(file,tensors)
                files[key] = str(file)
                digests[key] = sha(file)
                del tensors
                clear_device_cache()
            publish_json(marker,{'protocol':signature,'files':files,'cache_sha256':digests})
            del others,models,core,head
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
