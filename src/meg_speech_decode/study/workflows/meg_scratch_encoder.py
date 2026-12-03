"""Train a new spatial and temporal MEG encoder without pretrained MEG weights."""

from study_paths import clear_device_cache

import argparse
import fcntl
from itertools import product
from pathlib import Path
from time import perf_counter

import mne
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from brainmagick_audio_projection import fit_bases
from brainmagick_calibration import CalibrationData, corrected
from brainmagick_calibration_transfer import restore
from brainmagick_compact_phonetics import EvaluationBank, compact
from brainmagick_content import ContentFold, source_trials
from brainmagick_dual_window import align_metadata, hard_candidates
from brainmagick_mps import BATCH, PRE, RATE, ROOT, SHIFT, WIN, Inputs, cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint
from brainmagick_retrieval_cache import load_current, reference_rows
from brainmagick_retrieval_refinement import METRICS, OUT as REFINEMENT
from brainmagick_segment_match import MANIFEST, metric
from brainmagick_word_ranking import Rule
from brainmagick_wordrank_tuning import LateCheck, LateLayers
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN, STORIES
from mne_meg_topography import head_info, validate_geometry
from retest_phone_qc import sha


OUT = ROOT/'meg_scratch_encoder'
SEED, EPOCHS, STEPS, MINI = 281153, 26, 48, 24
WIDTH, ANCHORS, STRIDE = 112, 32, 3
POINTS, AUDIO_WIDTH = (WIN-SHIFT)//STRIDE,128
FRAME_CENTERS = np.arange(STRIDE//2,WIN-SHIFT,STRIDE)
WORD = slice(PRE//STRIDE,PRE//STRIDE+round(.80*RATE/STRIDE))
CHECKS = (2,4,8,12,16,20,24,EPOCHS)
ASSIGNMENTS = ((0.,.60,1.),*[(s,t,c) for s,t,c in product((0.,.55,1.),(.35,.60,1.),(.75,1.)) if (s,t,c)!=(0.,.60,1.)])
MIXES = (0.,.05,.12,.25,.45,.70)


def spatial_prior(data):
    transform = validate_geometry(data.roster,data.channels)
    info = head_info(data.roster[0],STORIES[0],data.channels)
    kind = np.array([int(s.strip()[-1])-1 for s in data.channels])
    positions = mne.transforms.apply_trans(transform,np.stack([c['loc'][:3] for c in info['chs']]))
    if not np.isfinite(positions).all() or tuple(np.bincount(kind))!=(102,102,102):
        raise ValueError('The spatial encoder needs the three sensor types at 102 positions')
    sites = positions[kind==0]
    chosen = [int(np.argmin(np.linalg.norm(sites-sites.mean(0),axis=1)))]
    while len(chosen)<ANCHORS:
        distances = np.linalg.norm(sites[:,None]-sites[chosen][None],axis=-1)
        chosen.append(int(distances.min(1).argmax()))
    center = np.repeat(sites[chosen],3,axis=0)
    preferred_type = np.tile(np.arange(3),ANCHORS)
    distance = np.linalg.norm(center[:,None]-positions[None],axis=-1)
    prior = -.5*(distance/.065)**2
    prior[preferred_type[:,None]!=kind[None]] -= 3.5
    return torch.as_tensor(prior,dtype=torch.float32)


class TemporalBlock(nn.Module):
    def __init__(self,dilation,attention):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.inward = nn.Linear(WIDTH,2*WIDTH)
        self.local = nn.Conv1d(WIDTH,WIDTH,7,padding=3*dilation,dilation=dilation,groups=WIDTH)
        self.outward = nn.Linear(WIDTH,WIDTH)
        self.attn = nn.MultiheadAttention(WIDTH,4,batch_first=True,dropout=.06) if attention else None
        self.attn_norm = nn.LayerNorm(WIDTH) if attention else None
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,2*WIDTH),nn.GELU(),
                                 nn.Dropout(.08),nn.Linear(2*WIDTH,WIDTH))
        self.dropout = nn.Dropout(.08)

    def forward(self,z):
        x = F.glu(self.inward(self.norm(z)),dim=-1).transpose(1,2)
        x = F.silu(self.local(x)).transpose(1,2)
        z = z+self.dropout(self.outward(x))
        if self.attn is not None:
            x = self.attn_norm(z)
            z = z+.6*self.dropout(self.attn(x,x,x,need_weights=False)[0])
        return z+.5*self.dropout(self.mlp(z))


class ScratchEncoder(nn.Module):
    def __init__(self,prior,people,phones):
        super().__init__()
        self.register_buffer('spatial_prior',prior)
        self.sensor = nn.Parameter(.12*torch.randn_like(prior))
        self.short = nn.Conv1d(len(prior),WIDTH//2,7,padding=3,stride=STRIDE)
        self.wide = nn.Conv1d(len(prior),WIDTH//2,17,padding=8,stride=STRIDE)
        self.norm = nn.LayerNorm(WIDTH)
        self.listen = nn.Embedding(people,2*WIDTH)
        nn.init.normal_(self.listen.weight,std=.025)
        self.position = nn.Parameter(.04*torch.randn(POINTS,WIDTH))
        self.time = nn.Sequential(TemporalBlock(1,False),TemporalBlock(2,True),
                                  TemporalBlock(4,False),TemporalBlock(1,True))
        self.neural = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,AUDIO_WIDTH))
        self.phones = nn.Linear(WIDTH,phones)

    def forward(self,signal,who,phone=False):
        sound = (self.spatial_prior+self.sensor).softmax(1) @ signal
        z = self.norm(torch.cat((self.short(sound),self.wide(sound)),dim=1).transpose(1,2))
        gain,bias = self.listen(who).unsqueeze(1).chunk(2,dim=-1)
        z = self.time(z*(1+.5*gain.tanh())+bias+self.position)
        return (self.neural(z),self.phones(z)) if phone else self.neural(z)


def audio_frames(fold,rows,mean,basis):
    pieces = []
    for i in range(0,len(rows),BATCH):
        sound = compact(fold.y(rows[i:i+BATCH]),mean,basis)
        pieces.append(sound.unflatten(1,(POINTS,STRIDE)).mean(2))
    return torch.cat(pieces)


def representations(z):
    return F.normalize(z.flatten(1),dim=1),F.normalize(z[:,WORD].flatten(1),dim=1)


def matching(z,full,near):
    x,y = representations(z)
    return .72*(x@full.T)+.28*(y@near.T)


def row_std(z):
    return (z-z.mean(-1,keepdim=True))/z.std(-1,keepdim=True).clamp_min(1e-5)


class TrainStory:
    def __init__(self,fold,entries,metadata,mean,basis):
        self.rows = [(s,t) for s,t,_ in entries]
        forms = np.array([w for _,_,w in entries])
        starts = np.array([t for _,t in self.rows])
        self.targets = audio_frames(fold,self.rows,mean,basis)
        self.full,self.near = representations(self.targets)
        grid = np.stack([fold.targets[r][0][FRAME_CENTERS] for r in self.rows])
        self.phones = torch.as_tensor(grid,device=fold.device,dtype=torch.long)
        self.neighbors = hard_candidates(self.rows,forms,[metadata[r]['phones'] for r in self.rows],12)[:,:8]
        self.random = [np.flatnonzero((forms!=w)&(abs(starts-starts[i])>=WIN)
                                      &~np.isin(np.arange(len(forms)),self.neighbors[i]))
                       for i,w in enumerate(forms)]
        self.uniform = [np.r_[a,b] for a,b in zip(self.random,self.neighbors,strict=True)]
        if min(map(len,self.random))<32 or min(map(len,self.uniform))<40:
            raise ValueError('Not enough nonoverlapping different words for scratch training')

    def draw(self,ids,rng,difficult,device):
        negative = np.stack([rng.choice(self.random[i] if difficult else self.uniform[i],
                                       32 if difficult else 40,replace=False) for i in ids])
        chosen = np.column_stack((ids,self.neighbors[ids],negative)) if difficult else np.column_stack((ids,negative))
        columns,lookup = np.unique(chosen,return_inverse=True)
        return (torch.as_tensor(columns,device=device),
                torch.as_tensor(lookup.reshape(chosen.shape),device=device))


def train_epoch(fold,model,training,opt,epoch):
    torch.manual_seed(SEED+epoch)
    rng = np.random.default_rng(SEED+epoch)
    model.train()
    stats = []
    for i in range(STEPS):
        story = training[i%len(training)]
        ids = rng.choice(len(story.rows),MINI,replace=False)
        p = rng.integers(len(fold.inputs.roster),size=MINI)
        x = fold.x([story.rows[j] for j in ids],p)
        who = torch.as_tensor(p,device=fold.device)
        by_channel = torch.as_tensor(rng.random((MINI,x.shape[1],1))>.055,device=fold.device)
        predicted,phone = model(x*by_channel,who,True)
        unique,index = story.draw(ids,rng,epoch>4,fold.device)
        logits = matching(predicted,story.full[unique],story.near[unique]).gather(1,index)
        exact = torch.zeros(len(ids),device=fold.device,dtype=torch.long)
        retrieve = F.cross_entropy(logits/.080,exact)
        frame = (1-F.cosine_similarity(predicted,story.targets[ids],dim=-1))
        labels = story.phones[ids]
        phone_loss = F.cross_entropy(phone.transpose(1,2),labels,ignore_index=-1,reduction='sum')
        phone_loss = phone_loss/(labels>=0).sum().clamp_min(1)
        loss = retrieve+.20*(.65*frame.mean()+.35*frame[:,WORD].mean())+.12*phone_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        stats.append(torch.stack((loss.detach(),retrieve.detach(),phone_loss.detach())))
    values = torch.stack(stats).mean(0).cpu().tolist()
    if not np.isfinite(values).all():
        raise FloatingPointError(f'{fold.held}: unstable new MEG training at epoch {epoch}')
    return dict(zip(('total','retrieval','phonemes'),values,strict=True))


class Split:
    def __init__(self,fold,entries,mean,basis,file):
        self.fold = fold
        self.rows = [(s,t) for s,t,_ in entries]
        self.data = CalibrationData(file,fold.device,Rule(temperature=.60,count=1.))
        self.full,self.near = representations(audio_frames(fold,self.rows,mean,basis))
        self.index = self.data.truth.argsort()

    @torch.inference_mode()
    def queries(self,model,rows):
        model.eval()
        scores = []
        for p in self.data.people:
            batches = []
            for i in range(0,len(rows),BATCH):
                group = rows[i:i+BATCH]
                people = np.full(len(group),p,dtype=np.int64)
                x = self.fold.x(group,people)
                z = model(x,torch.as_tensor(people,device=self.fold.device))
                batches.append(matching(z,self.full,self.near)[:,self.index])
            scores.append(row_std(torch.cat(batches)))
        return torch.stack(scores)

    def measure(self,z,temp=.60,count=1.,extras=False):
        return self.data.measure(z,Rule(temperature=temp,count=count),extras)

    def calibrated(self,raw,control,strength):
        return raw-strength*control[:,None,:]

    def profile(self,model,refs):
        tables = self.queries(model,refs)
        profile = .35*tables.mean(1)+.65*tables.topk(max(1,len(refs)//8),dim=1).values.mean(1)
        return profile-profile.mean(1,keepdim=True)


def fit(fold,model,train,valid,work,protocol,parameters):
    opt = torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.014)
    path = work/'resume.pt'
    history,best = [],None
    if path.exists():
        save = torch.load(path,map_location='cpu',weights_only=True)
        if save['protocol']!=protocol:
            raise ValueError(f'{fold.held}: training resume came from a different protocol')
        model.load_state_dict(save['model'])
        opt.load_state_dict(save['optimizer'])
        history,best = save['history'],save['best']
        print(f'{fold.held}: resuming after epoch {len(history)}',flush=True)
    for epoch in range(len(history)+1,EPOCHS+1):
        tick = perf_counter()
        ramp = min(1.,epoch/3)
        scale = .20+.80*(1+np.cos(np.pi*(epoch-1)/(EPOCHS-1)))/2
        opt.param_groups[0]['lr'] = float(.0012*scale*ramp)
        record = {'epoch':epoch,'training':train_epoch(fold,model,train,opt,epoch)}
        if epoch in CHECKS:
            val = np.mean([x.measure(x.queries(model,x.rows)).mean(0) for x in valid],axis=0).tolist()
            record['validation'] = val
            if best is None or metric(val)>metric(best['validation']):
                best_path = work/f'epoch_{epoch:02}.pt'
                save_checkpoint(best_path,{'protocol':protocol,'model':cpu_weights(model),**parameters})
                best = {'epoch':epoch,'validation':val,'sha256':sha(best_path),'file':best_path.name}
        record['seconds'] = perf_counter()-tick
        history.append(record)
        save_checkpoint(path,{'protocol':protocol,'model':cpu_weights(model),
                              'optimizer':opt.state_dict(),'history':history,'best':best})
        publish_json(work/'training.json',{'history':history,'best':best})
        shown = '' if 'validation' not in record else f', validation {(100*np.asarray(val)).round(2)}'
        print(f'{fold.held}: epoch {epoch}/{EPOCHS}, loss {record["training"]["total"]:.3f}'
              f'{shown}, {record["seconds"]:.1f}s',flush=True)
    if best is None or sha(work/best['file'])!=best['sha256']:
        raise ValueError(f'{fold.held}: missing or modified selected scratch weights')
    model.load_state_dict(torch.load(work/best['file'],map_location='cpu',weights_only=True)['model'])
    return best


def scratch_calibration(model,fold,splits):
    measures,raws,profiles = {},{},{}
    for story,split in splits.items():
        raw = split.queries(model,split.rows)
        raws[story] = raw
        profiles[story] = split.profile(model,reference_rows(fold,story))
    for strength,temp,count in ASSIGNMENTS:
        measures[strength,temp,count] = np.mean([
            split.measure(split.calibrated(raws[s],profiles[s],strength),temp,count).mean(0)
            for s,split in splits.items()],axis=0).tolist()
    params = max(ASSIGNMENTS,key=lambda k:metric(measures[k]))
    print(f'{fold.held}: standalone calibration {params}, validation '
          f'{(100*np.array(measures[params])).round(2)}',flush=True)
    return params,raws,profiles,measures[params]


class Reference:
    def __init__(self,inputs,held,trials,tracks,metadata,config,device):
        self.fold = ContentFold(inputs,held,trials,tracks)
        self.fold.device = device
        self.metadata,self.config = metadata,config
        self.model,self.head,self.mean,self.basis,self.alpha,self.adjustment,self.pool,_,_ = load_current(self.fold)
        self.calibration = restore(config['base']['calibration'])
        self.warm = None
        if config['weight']:
            path = Path(config['checkpoint'])
            if sha(path)!=config['sha256']:
                raise ValueError(f'{held}: baseline model changed')
            self.warm = LateLayers(self.model.core).to(device).eval().requires_grad_(False)
            self.warm.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])

    def anchor(self,file,entries):
        fold = self.fold
        data = CalibrationData(file,fold.device,self.pool)
        refs = self.config['base']['reference_listeners']
        result = corrected(data,data.shared(refs),self.calibration)
        if self.warm is not None:
            bank = EvaluationBank(fold,entries,self.metadata,self.mean,self.basis,self.alpha,self.pool)
            test = LateCheck(fold,self.model,self.head,self.adjustment,bank,data,self.calibration,refs,False)
            result += self.config['weight']*test.delta(self.warm)
        return result,data.with_pooling(self.calibration)


def combined(anchor,score,w):
    return ((1-w)*anchor+w*(anchor.mean(-1,keepdim=True)+
                            anchor.std(-1,keepdim=True)*row_std(score))) if w else anchor


def blend_validation(ref,valid,entries,files,raw,profiles,strength):
    scores = {w:[] for w in MIXES}
    for s,v in valid.items():
        base,pool = ref.anchor(files[s],entries[s])
        new = v.calibrated(raw[s],profiles[s],strength)
        for weight in MIXES:
            scores[weight].append(v.data.measure(combined(base,new,weight),pool).mean(0))
    result = {k:np.mean(z,axis=0).tolist() for k,z in scores.items()}
    return max(MIXES,key=lambda w:metric(result[w])),result


def run(stories):
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials,tracks,_,annotation,phones = source_trials(inputs)
    metadata = align_metadata(trials)
    words = {(s,t):w for pile in trials.values() for s,t,w in pile}
    config = read_json(MANIFEST)['late_audio']
    prior = spatial_prior(inputs)
    OUT.mkdir(exist_ok=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for held in stories:
            cache = read_json(REFINEMENT/held/'cache.json')
            source = cache['protocol']['source']['source']
            if source['annotations']!=annotation or source['phone_files']!=phones:
                raise ValueError(f'{held}: candidate bank changed')
            protocol = {'code':sha(Path(__file__)),'control':config[held],'cache':cache['cache_sha256'],
                        'seed':SEED,'epochs':EPOCHS,'steps':STEPS,'batch':MINI,'width':WIDTH,
                        'initialization':'random weights with a fixed spatial prior and fixed audio features'}
            work = OUT/held
            work.mkdir(exist_ok=True)
            path = work/'comparison.json'
            if path.exists():
                if read_json(path)['protocol']!=protocol:
                    raise ValueError(f'{held}: prior scratch experiment is incompatible')
                continue
            if any(sha(Path(p))!=cache['cache_sha256'][k] for k,p in cache['files'].items()):
                raise ValueError(f'{held}: earlier score cache changed')
            fold = ContentFold(inputs,held,trials,tracks)
            fold.initialize(device)
            mean,bases,_ = fit_bases(fold)
            basis = bases['audio128_equalized'].to(device)
            mean = mean.to(device)
            parameters = {'audio_mean':mean.cpu(),'audio_basis':basis.cpu(),
                          'sensor_median':torch.from_numpy(fold.median),'sensor_scale':torch.from_numpy(fold.scale),
                          'wav_mean':torch.from_numpy(fold.y_mean),'wav_scale':torch.from_numpy(fold.y_scale),
                          'phones':fold.phone_symbols.tolist(),'participants':inputs.roster,'channels':inputs.channels}
            torch.manual_seed(SEED)
            model = ScratchEncoder(prior,len(inputs.roster),len(fold.phone_symbols)).to(device)
            train = [TrainStory(fold,[(s,t,words[s,t]) for s,t in fold.train if s==story],metadata,mean,basis)
                     for story in fold.split_counts]
            entries = {story:[(s,t,words[s,t]) for s,t in fold.validation if s==story]
                       for story in fold.split_counts}
            valid = {s:Split(fold,part,mean,basis,cache['files'][s]) for s,part in entries.items()}
            print(f'{held}: training a new MEG encoder from random weights',flush=True)
            best = fit(fold,model,train,list(valid.values()),work,protocol,parameters)
            del train
            clear_device_cache()
            params,raws,profiles,scratch_val = scratch_calibration(model,fold,valid)
            reference = Reference(inputs,held,trials,tracks,metadata,config[held],device)
            weight,validation = blend_validation(reference,valid,entries,cache['files'],raws,profiles,params[0])
            if not np.allclose(validation[0.],config[held]['validation'],atol=1e-6,rtol=0.):
                raise ValueError(f'{held}: old calibration did not reproduce on validation')
            print(f'{held}: evaluating the selected scratch model and blend {weight}',flush=True)
            test = Split(fold,fold.test,mean,basis,cache['files']['test'])
            raw = test.queries(model,test.rows)
            profile = test.profile(model,reference_rows(fold,held))
            scratch = test.calibrated(raw,profile,params[0])
            onset = np.asarray([t for _,t,_ in fold.test])
            if np.min(abs(onset-np.roll(onset,len(onset)//2)))<30*RATE:
                raise ValueError(f'{held}: displaced MEG windows remain close to the target')
            shifted = test.calibrated(raw.roll(len(test.rows)//2,dims=1),profile,params[0])
            baseline,pool = reference.anchor(cache['files']['test'],fold.test)
            results = {'baseline':test.data.measure(baseline,pool,True),
                       'scratch':test.measure(scratch,params[1],params[2],True),
                       'combined':test.data.measure(combined(baseline,scratch,weight),pool,True),
                       'scratch_shifted':test.measure(shifted,params[1],params[2],True)}
            people = [inputs.roster[j] for j in test.data.people]
            previous = read_json(Path(config[held]['report']))
            known = np.asarray([[previous['test']['audio'][p][m] for m in METRICS] for p in people])
            if not np.allclose(results['baseline'],known,atol=1e-6,rtol=0.):
                raise ValueError(f'{held}: old accuracy did not reproduce on test')
            mapped = {k:{p:dict(zip(METRICS,map(float,r),strict=True))
                         for p,r in zip(people,value,strict=True)} for k,value in results.items()}
            publish_json(path,{'protocol':protocol,'selected':best,'scratch_calibration':params,
                               'scratch_validation':scratch_val,'validation_mixture':validation,
                               'blend':weight,'windows':len(fold.test),'test':mapped,
                               'parameters':sum(p.numel() for p in model.parameters())})
            print(f'{held}: test '
                  f'{ {k:(100*x.mean(0)[:3]).round(3).tolist() for k,x in results.items()} }',flush=True)
            del valid,test,reference,model
            clear_device_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=BIRCH_TRAIN,default=list(BIRCH_TRAIN))
    run(parser.parse_args().held)
