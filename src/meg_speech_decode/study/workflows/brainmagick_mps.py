"""Local BrainMagick-style speech retrieval, with no external data transmission.

Method: Défossez et al., Nature Machine Intelligence 2023, doi:10.1038/s42256-023-00714-5.
MPS port of the local 35-participant, four-story adapter. It uses the original
MEG and XLSR caches and compares validation-selected checkpoints from the same
trajectory after four epochs and after the full budget.
"""
from study_paths import WORKSPACE, clear_device_cache

import argparse
import csv
import fcntl
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import mne
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = WORKSPACE
from meg_sync import WAVS
from gpu_backend import requested_device


RATE, WIN, PRE, LAG = 120, 360, 60, .15
SHIFT = round(RATE*LAG)
BLOCK = 12*RATE
BASELINE_EPOCHS, EPOCHS, BATCH, STEPS, PARTICIPANTS, SEED = 4, 12, 32, 128, 35, 2036
TMP = WORKSPACE / 'cache'
AUDIO = TMP / 'MEG_brainmagick_full'
SENSORS = TMP / 'MEG_brainmagick_sensor_cache'
QC = TMP / 'MEG_alignment_QC_trigger_augmented'
EVENTS = TMP / 'MEG_events_all_stories.csv'


def subjects_and_layout(directory, qc, subjects):
    good=None
    positions={}
    clocks={}
    for subject in subjects:
        for s in WAVS:
            stem=f'{subject}_{s}_raw_tsss_mc_trans'
            raw=mne.io.read_raw_fif(directory/f'{stem}.fif',preload=False,verbose='ERROR')
            try:
                names=set(raw.copy().pick('meg',exclude='bads').ch_names)
                good=names if good is None else good & names
                if not positions:
                    layout=mne.channels.find_layout(raw.info,ch_type='meg')
                    positions={k.replace(' ',''):v[:2] for k,v in zip(layout.names,layout.pos)}
            finally:
                raw.close()
            record = read_json(qc / f'{stem}.json')
            if record['subject'] != subject or record['status'] != 'aligned':
                raise ValueError(f'Invalid alignment record: {stem}')
            clocks[subject, s] = record['alignment']
    channels=sorted(k for k in good if k.replace(' ','') in positions)
    if len(channels)<60:
        raise ValueError('Could not map enough MEG sensors onto 2-D layout')
    p=np.stack([positions[k.replace(' ','')] for k in channels])
    p=.1+.8*(p-p.min(0))/np.maximum(p.max(0)-p.min(0),1e-8)
    return channels, p, clocks


class BrainEncoder(nn.Module):
    def __init__(self, xy,n_subjects):
        super().__init__()
        p=torch.as_tensor(xy,dtype=torch.float32)
        k=torch.cartesian_prod(torch.arange(1,33),torch.arange(1,33)).float()
        angles=2*math.pi*p@k.T
        self.register_buffer('basis',torch.cat((angles.cos(),angles.sin()),dim=1))
        self.register_buffer('positions',p)
        self.merge=nn.Parameter(torch.randn(270,2048)/2048**.5)
        self.stem=nn.Conv1d(270,270,1)
        self.subject=nn.Parameter(torch.eye(270).repeat(n_subjects,1,1))
        self.layers=nn.ModuleList()
        self.gates=nn.ModuleDict()
        for i in range(10):
            d=2**(i%5)
            self.layers.append(nn.Sequential(nn.Conv1d(270 if i==0 else 320,320,3,padding=d,dilation=d),
                                             nn.BatchNorm1d(320),nn.GELU()))
            if i%2==1:
                self.gates[str(i)]=nn.Sequential(nn.Conv1d(320,640,3,padding=1),nn.GLU(dim=1))
        self.output=nn.Sequential(nn.Conv1d(320,640,1),nn.GELU(),nn.Conv1d(640,1024,1))

    def encode(self,x,person):
        logits=self.merge@self.basis.T
        if self.training:
            center = torch.rand(2, device='cpu').to(x.device)
            mask=(self.positions-center).norm(dim=1)<.2
            logits=logits.masked_fill(mask,-1e5)
        x=self.stem(logits.softmax(dim=1)@x)
        x=torch.bmm(self.subject[person],x)
        for i,layer in enumerate(self.layers):
            y=layer(x)
            x=y+x if y.shape==x.shape else y
            if str(i) in self.gates:
                x=self.gates[str(i)](x)
        return x

    def forward(self,x,person):
        return self.output(self.encode(x,person))


def scores(y,c):
    return y.flatten(1)@F.normalize(c.flatten(1),dim=1).T


def read_json(path):
    return json.loads(path.read_text())


def publish_json(path, data):
    temporary = path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def save_checkpoint(path, data):
    temporary = path.with_suffix('.pending.pt')
    torch.save(data, temporary)
    temporary.replace(path)


def run_lock_path(work):
    # Workspace sync can replace a file while a process holds a lock on its old inode.
    key = hashlib.sha256(str(work.resolve()).encode()).hexdigest()
    return TMP / f'meg_brainmagick_mps_{key}.lock'


def cpu_weights(model):
    return {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}


class Inputs:
    def __init__(self):
        roster_file = SENSORS / 'sensor_roster.json'
        signature = read_json(roster_file)
        self.roster = signature['subjects']
        if len(self.roster) != PARTICIPANTS or len(set(self.roster)) != PARTICIPANTS:
            raise ValueError('Expected the original 35 distinct participants')
        self.channels, self.xy, self.clocks = subjects_and_layout(TMP / 'MEG_audio_dataset', QC, self.roster)
        if signature['sfreq'] != RATE or signature['channels'] != self.channels:
            raise ValueError('MEG cache sample rate or channel order changed')
        self.audio = {}
        self.meg = {}
        digest = hashlib.sha256()
        digest.update(EVENTS.read_bytes())
        digest.update(roster_file.read_bytes())
        for story in WAVS:
            audio_file = AUDIO / f'{story}.wav2vec.npy'
            self.audio[story] = self.load_cache(audio_file, 1024, digest)
            for person in self.roster:
                meg_file = SENSORS / f'{person}_{story}.brain.npy'
                self.meg[person, story] = self.load_cache(meg_file, len(self.channels), digest)
                qc_file = QC / f'{person}_{story}_raw_tsss_mc_trans.json'
                digest.update(qc_file.read_bytes())
        self.fingerprint = digest.hexdigest()
        with EVENTS.open(newline='', encoding='utf-8-sig') as events:
            self.events = list(csv.DictReader(events))

    @staticmethod
    def load_cache(path, columns, digest):
        array = np.load(path, mmap_mode='r', allow_pickle=False)
        if array.ndim != 2 or array.shape[1] != columns or array.dtype != np.float32:
            raise ValueError(f'Unexpected cache shape or dtype: {path}')
        info = path.stat()
        digest.update(f'{path.name}:{info.st_size}:{info.st_mtime_ns}\n'.encode())
        return array

    def window_start(self, story, start, subject):
        clock = self.clocks[subject, story]
        return round(RATE * (clock['offset_s'] + clock['scale'] * (start / RATE)))

    def eligible(self, story, start):
        if not (0 <= start and start + WIN <= len(self.audio[story])
                and start // BLOCK == (start + WIN - 1) // BLOCK):
            return False
        for subject in self.roster:
            first = self.window_start(story, start, subject)
            if not 0 <= first <= len(self.meg[subject, story]) - WIN:
                return False
        return True


class Fold:
    def __init__(self, inputs, held):
        self.inputs = inputs
        self.held = held
        self.train, self.validation = [], []
        for story, audio in inputs.audio.items():
            if story == held:
                continue
            cut = (int(.8 * len(audio)) // BLOCK) * BLOCK
            for start in range(0, len(audio) - WIN, 60):
                if inputs.eligible(story, start):
                    (self.train if start + WIN <= cut else self.validation).append((story, start))
        self.test = []
        for row in inputs.events:
            if row['story_id'] == held:
                start = round(float(row['audio_start_s']) * RATE) - PRE
                if inputs.eligible(held, start):
                    self.test.append((held, start, row['word'].casefold()))
        if min(len(self.train), len(self.validation), len(self.test)) < BATCH:
            raise ValueError(f'Insufficient 3-second windows in fold {held}')
        self.baseline = read_json(TMP / f'MEG_brainmagick_35_{held}' / 'report.json')
        expected = dict(
            held_out=held, selected_participants=PARTICIPANTS, train_batch=BATCH,
            distinct_train=len(self.train), distinct_val=len(self.validation),
            candidates=len(self.test), candidate_words=len({word for _, _, word in self.test}),
            updates_per_epoch=STEPS, epochs=BASELINE_EPOCHS, audio_prefix_seconds=0,
        )
        if (any(self.baseline[key] != value for key, value in expected.items())
                or [item['participant'] for item in self.baseline['results']] != inputs.roster):
            raise ValueError(f'Inputs do not match the four-epoch CPU fold {held}')
        print(f'{held}: {len(self.train)} train, {len(self.validation)} validation, '
              f'{len(self.test)} test windows, {len(inputs.roster)} participants', flush=True)

    def sample(self, rows, size):
        return [rows[i] for i in self.rng.choice(len(rows), size, replace=False)]

    def raw_x(self, entries, indices):
        windows = []
        for (story, start), index in zip(entries, indices, strict=True):
            person = self.inputs.roster[index]
            first = self.inputs.window_start(story, start, person)
            windows.append(self.inputs.meg[person, story][first:first + WIN].T)
        values = np.stack(windows)
        return (values - values[:, :, :PRE].mean(axis=2, keepdims=True))[:, :, SHIFT:]

    def raw_y(self, entries):
        return np.stack([self.inputs.audio[s][i:i + WIN - SHIFT].T for s, i in entries])

    def x(self, entries, indices):
        normalized = (self.raw_x(entries, indices) - self.median[None, :, None]) / self.scale[None, :, None]
        return torch.from_numpy(np.clip(normalized, -20, 20)).to(self.device)

    def y(self, entries):
        normalized = (self.raw_y(entries) - self.y_mean[None, :, None]) / self.y_scale[None, :, None]
        return torch.from_numpy(normalized).to(self.device)

    def people(self, size):
        return self.rng.integers(len(self.inputs.roster), size=size)

    def initialize(self, device):
        self.device = device
        self.rng = np.random.default_rng(SEED)
        norm_sample = self.sample(self.train, min(96, len(self.train)))
        xr = self.raw_x(norm_sample, self.people(len(norm_sample)))
        q1, self.median, q3 = np.quantile(
            xr.transpose(1, 0, 2).reshape(len(self.inputs.channels), -1),
            (.25, .5, .75), axis=1,
        ).astype(np.float32)
        self.scale = (q3 - q1).clip(1e-18)
        ac = np.stack([self.inputs.audio[s][i:i + WIN:6] for s, i in norm_sample])
        self.y_mean = ac.mean(axis=(0, 1))
        self.y_scale = ac.std(axis=(0, 1)).clip(1e-4)
        self.reference = [(self.sample(self.validation, BATCH), self.people(BATCH)) for _ in range(8)]

    def loss(self, model, entries, indices):
        x = self.x(entries, indices)
        y = self.y(entries)
        people = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        labels = torch.arange(len(x), device=self.device)
        return F.cross_entropy(scores(model(x, people), y), labels)

    def train_epoch(self, model, optimizer, epoch, steps):
        model.train()
        losses = []
        for step in range(1, steps + 1):
            start = perf_counter()
            loss = self.loss(model, self.sample(self.train, BATCH), self.people(BATCH))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            value = float(loss.detach().item())
            if not np.isfinite(value):
                raise FloatingPointError(f'Nonfinite MPS training loss: {self.held}, {epoch=}, {step=}')
            losses.append(value)
            if step == 1 or step % 10 == 0:
                print(f'{self.held} epoch {epoch}, update {step}/{steps}, '
                      f'loss={value:.5f}, step={perf_counter() - start:.2f}s', flush=True)
        return float(np.mean(losses))

    @torch.inference_mode()
    def validate(self, model):
        model.eval()
        value = float(np.mean([self.loss(model, rows, people).item() for rows, people in self.reference]))
        if not np.isfinite(value):
            raise FloatingPointError(f'Nonfinite MPS validation loss: {self.held}')
        return value

    @torch.inference_mode()
    def evaluate(self, model, states, smoke=False):
        test = self.test[:2 * BATCH] if smoke else self.test
        rows = [(story, start) for story, start, _ in test]
        vocabulary, target = np.unique([word for _, _, word in test], return_inverse=True)
        candidates = torch.empty((len(rows), 1024 * (WIN - SHIFT)), device=self.device)
        for start in range(0, len(rows), 128):
            group = rows[start:start + 128]
            candidates[start:start + len(group)] = F.normalize(self.y(group).flatten(1), dim=1)
        target_words = torch.from_numpy(target).to(self.device)[:, None]
        indicator = F.one_hot(torch.from_numpy(target), num_classes=len(vocabulary)).float().to(self.device)
        target_segments = torch.arange(len(rows), device=self.device)[:, None]
        results = {}
        for label, state in states.items():
            model.load_state_dict(state['weights'])
            model.eval()
            participants = []
            roster = self.inputs.roster[:1] if smoke else self.inputs.roster
            for index, person in enumerate(roster):
                predictions = []
                for start in range(0, len(rows), BATCH):
                    group = rows[start:start + BATCH]
                    indices = np.full(len(group), index, dtype=np.int64)
                    indices_device = torch.as_tensor(indices, device=self.device)
                    predictions.append(model(self.x(group, indices), indices_device).flatten(1) @ candidates.T)
                similarity = torch.cat(predictions)
                if not torch.isfinite(similarity).all().item():
                    raise FloatingPointError(f'Nonfinite test scores: {self.held}, {person}')
                ranks = torch.argsort(similarity, dim=1, descending=True)
                word_ranks = torch.argsort(similarity.softmax(1) @ indicator, dim=1, descending=True)
                scores_at_k = {'participant': person}
                for name, order, truth in [('segments', ranks, target_segments), ('words', word_ranks, target_words)]:
                    for k in (1, 10):
                        scores_at_k[f'{name}_top{k}'] = (order[:, :k] == truth).any(1).float().mean().item()
                participants.append(scores_at_k)
                if len(participants) == 1 or len(participants) % 5 == 0:
                    print(f'{self.held} test {label}: {len(participants)}/{len(roster)}', flush=True)
            results[label] = {
                'epoch': state['epoch'],
                'validation': state['validation'],
                'results': participants,
                'mean': {key: float(np.mean([row[key] for row in participants]))
                         for key in participants[0] if key != 'participant'},
            }
        return results


def run_fold(fold, device, work, epochs, smoke=False, continue_from=None):
    torch.manual_seed(SEED)
    fold.initialize(device)
    model = BrainEncoder(fold.inputs.xy, PARTICIPANTS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, foreach=False)
    if smoke:
        started = perf_counter()
        train = fold.train_epoch(model, optimizer, epoch=1, steps=4)
        validation = fold.validate(model)
        probe = {'epoch': 1, 'validation': validation, 'weights': cpu_weights(model)}
        fold.evaluate(model, {'smoke': probe}, smoke=True)
        result = {'story': fold.held, 'device': str(device), 'steps': 4, 'batch': BATCH,
                  'train': train, 'validation': validation, 'seconds': perf_counter() - started}
        publish_json(work / 'smoke.json', result)
        print(f'MPS smoke complete: {result}', flush=True)
        return

    work.mkdir(exist_ok=True)
    protocol = {'held_out': fold.held, 'inputs': fold.inputs.fingerprint, 'seed': SEED,
                'device': str(device), 'participants': PARTICIPANTS, 'batch': BATCH,
                'steps': STEPS, 'epoch_budget': epochs, 'short_budget': BASELINE_EPOCHS}
    checkpoint = work / 'resume.pt'
    report_file = work / 'report.json'
    base_report = None
    result_fields = ['first4', 'extended']
    if continue_from:
        base_report = read_json(continue_from / 'report.json')
        base_protocol = base_report['protocol']
        base_budget = base_protocol['epoch_budget']
        if (not BASELINE_EPOCHS < base_budget < epochs
                or len(base_report['losses']) != base_budget
                or any(base_protocol[key] != value for key, value in protocol.items()
                       if key != 'epoch_budget')):
            raise ValueError(f'Invalid continuation source: {continue_from}')
        protocol['resumed_from_budget'] = base_budget
        result_fields.append('previous_budget')
    if report_file.exists():
        report = read_json(report_file)
        if (report['protocol'] != protocol or len(report['losses']) != epochs
                or any(len(report[key]['results']) != PARTICIPANTS for key in result_fields)
                or not all((work / f'{name}.pt').stat().st_size > 0 for name in ('best', 'best_first4'))):
            raise ValueError(f'Invalid existing report: {report_file}')
        print(f'{fold.held}: already complete', flush=True)
        return

    history, best, short = [], None, None
    resume_file, resume_protocol = checkpoint, protocol
    if base_report and not resume_file.exists():
        resume_file, resume_protocol = continue_from / 'resume.pt', base_report['protocol']
    if resume_file.exists():
        saved = torch.load(resume_file, map_location='cpu', weights_only=True)
        if saved['protocol'] != resume_protocol:
            raise ValueError(f'Run parameters changed since {resume_file}')
        history, best, short = saved['losses'], saved['best'], saved['short']
        if base_report and history[:base_budget] != base_report['losses']:
            raise ValueError(f'Continuation history differs from {continue_from}')
        if base_report and resume_file != checkpoint and len(history) != base_budget:
            raise ValueError(f'Continuation checkpoint is not from epoch {base_budget}')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng'])
        fold.rng.bit_generator.state = saved['numpy_rng']
        restored = fold.validate(model)
        if not np.isclose(restored, history[-1]['validation'], atol=2e-5, rtol=1e-5):
            raise RuntimeError(f'Validation after restoring {resume_file} differs from the saved result')
        print(f'{fold.held}: resume after epoch {len(history)}', flush=True)
        del saved
    elif base_report:
        raise FileNotFoundError(resume_file)

    progress_file = work / 'progress.json'
    publish_json(progress_file, {'protocol': protocol, 'losses': history, 'status': 'training'})
    for epoch in range(len(history) + 1, epochs + 1):
        started = perf_counter()
        train = fold.train_epoch(model, optimizer, epoch, STEPS)
        validation = fold.validate(model)
        point = {'epoch': epoch, 'train': train, 'validation': validation, 'seconds': perf_counter() - started}
        history.append(point)
        if best is None or validation < best['validation']:
            best = {'epoch': epoch, 'validation': validation, 'weights': cpu_weights(model)}
        if epoch == BASELINE_EPOCHS:
            short = best
        save_checkpoint(checkpoint, {'protocol': protocol, 'model': model.state_dict(),
                                     'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
                                     'numpy_rng': fold.rng.bit_generator.state, 'losses': history,
                                     'best': best, 'short': short})
        publish_json(progress_file, {'protocol': protocol, 'losses': history, 'status': 'training'})
        print(f'{fold.held}: {json.dumps(point)}', flush=True)

    publish_json(progress_file, {'protocol': protocol, 'losses': history, 'status': 'evaluating'})
    if base_report:
        previous = base_report['extended']
        evaluation = {'first4': base_report['first4'], 'previous_budget': previous}
        if best['epoch'] == previous['epoch']:
            evaluation['extended'] = previous
        else:
            evaluation.update(fold.evaluate(model, {'extended': best}))
    else:
        states = {'first4': short}
        if best['epoch'] != short['epoch']:
            states['extended'] = best
        evaluation = fold.evaluate(model, states)
        if 'extended' not in evaluation:
            evaluation['extended'] = evaluation['first4']
    scaling = {'subjects': fold.inputs.roster, 'channels': fold.inputs.channels, 'held': fold.held,
               'input_median': torch.from_numpy(fold.median), 'input_iqr': torch.from_numpy(fold.scale),
               'output_mean': torch.from_numpy(fold.y_mean), 'output_scale': torch.from_numpy(fold.y_scale),
               'version': 'brainmagick_method_local_mps'}
    save_checkpoint(work / 'best_first4.pt', {**scaling, 'model': short['weights']})
    save_checkpoint(work / 'best.pt', {**scaling, 'model': best['weights']})
    publish_json(report_file, {'protocol': protocol, 'losses': history, **evaluation,
                               'candidates': fold.baseline['candidates'],
                               'candidate_words': fold.baseline['candidate_words'],
                               'chance_segment_top1': fold.baseline['chance_segment_top1'],
                               'chance_segment_top10': fold.baseline['chance_segment_top10'],
                               'frequency_word_top10': fold.baseline['frequency_word_top10']})
    publish_json(progress_file, {'protocol': protocol, 'losses': history, 'status': 'complete'})
    print(f'{fold.held}: published {report_file}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify the inputs and legacy split on CPU')
    parser.add_argument('--held', choices=WAVS, help='Run a specific held-out story')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--work', type=Path, help='Output directory')
    parser.add_argument('--continue-from', type=Path, help='Resume a completed shorter run into a new directory')
    args = parser.parse_args()
    if args.epochs <= BASELINE_EPOCHS:
        parser.error(f'--epochs must exceed {BASELINE_EPOCHS}')
    stories = [args.held] if args.held else list(WAVS)
    if args.check:
        inputs = Inputs()
        for name in stories:
            Fold(inputs, name)
        return
    work = args.work or ROOT / f'brainmagick_mps_{args.epochs}'
    source = args.continue_from
    if source and source.resolve() == work.resolve():
        parser.error('--continue-from must point to a different directory than --work')
    work.mkdir(parents=True, exist_ok=True)
    with run_lock_path(work).open('a') as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if source:
            print(f'Waiting for {source} to finish before continuing its checkpoints', flush=True)
            with run_lock_path(source).open('a') as source_lock:
                fcntl.flock(source_lock, fcntl.LOCK_SH)
        torch.set_num_threads(3)
        torch.set_num_interop_threads(1)
        device = requested_device('mps')
        print(f'Execution backend: {device}; PyTorch {torch.__version__}', flush=True)
        inputs = Inputs()
        run_fold(Fold(inputs, stories[0]), device, work, args.epochs, smoke=True)
        clear_device_cache()
        for name in stories:
            run_fold(Fold(inputs, name), device, work / name, args.epochs,
                     continue_from=source / name if source else None)
            clear_device_cache()
    print('BrainMagick queue complete', flush=True)


if __name__ == '__main__':
    main()
