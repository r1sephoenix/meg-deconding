"""Train a shared BrainMagick encoder on 28 people and test on 7 other people."""

from study_paths import clear_device_cache

import argparse
import fcntl
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_mps import (BATCH, RATE, SEED, STEPS, WAVS, WIN, BrainEncoder, Fold, Inputs,
                             cpu_weights, publish_json, read_json, run_lock_path, save_checkpoint, scores)
from followup_fixed import OUT
from gpu_backend import requested_device
from retest_retrieval import Retrieval


SPLIT_SEED = 271126
TRAIN_EPOCHS = 20
CAL_SECONDS, CAL_UPDATES, CAL_BATCH = 60, 48, 16
LR = 3e-4


class SharedFold(Fold):
    def __init__(self, inputs, held, train_people):
        super().__init__(inputs, held)
        self.train_people = np.asarray(train_people)

    def people(self, size):
        return self.rng.choice(self.train_people, size=size, replace=True)

    def loss(self, model, entries, indices):
        x = self.x(entries, indices)
        y = self.y(entries)
        labels = torch.arange(len(x), device=self.device)
        layer = torch.zeros_like(labels)
        return F.cross_entropy(scores(model(x, layer), y), labels)


def training(fold, model, optimizer, work, protocol, epochs):
    checkpoint = work / 'resume.pt'
    history, best = [], None
    if checkpoint.is_file():
        previous = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if previous['protocol'] != protocol:
            raise ValueError(f'Incompatible transfer checkpoint: {checkpoint}')
        history, best = previous['history'], previous['best']
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        torch.set_rng_state(previous['torch_rng'])
        fold.rng.bit_generator.state = previous['numpy_rng']
        if not np.isclose(fold.validate(model), history[-1]['validation'], atol=2e-5, rtol=1e-5):
            raise ValueError(f'Validation mismatch after restoring {checkpoint}')
        del previous
        print(f'{fold.held}: resuming transfer after epoch {len(history)}', flush=True)
    for epoch in range(len(history) + 1, epochs + 1):
        start = perf_counter()
        train = fold.train_epoch(model, optimizer, epoch, STEPS)
        validation = fold.validate(model)
        point = {'epoch': epoch, 'train': train, 'validation': validation, 'seconds': perf_counter() - start}
        history.append(point)
        if best is None or validation < best['validation']:
            best = {'epoch': epoch, 'validation': validation, 'weights': cpu_weights(model)}
        save_checkpoint(checkpoint, {'protocol': protocol, 'model': model.state_dict(),
                                     'optimizer': optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
                                     'numpy_rng': fold.rng.bit_generator.state, 'history': history, 'best': best})
        print(f'{fold.held}: transfer epoch {epoch}/{epochs}, validation={validation:.5f} '
              f'({point["seconds"]:.1f}s)', flush=True)
    return history, best


def calibrate(fold, model, actual_index, windows):
    model.eval()
    optimizer = torch.optim.Adam([model.subject], lr=LR, foreach=False)
    rng = np.random.default_rng(SPLIT_SEED)
    losses = []
    for _ in range(CAL_UPDATES):
        choices = rng.choice(len(windows), CAL_BATCH, replace=False)
        batch = [windows[i] for i in choices]
        loss = fold.loss(model, batch, np.full(CAL_BATCH, actual_index, dtype=np.int64))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().item()))
    if not np.isfinite(losses).all():
        raise FloatingPointError(f'Nonfinite calibration loss for {fold.held}/{actual_index}')
    return [float(np.mean(losses[:8])), float(np.mean(losses[-8:]))]


def run(inputs, story, device, train_people, test_people, epochs):
    work = OUT / f'transfer_{story}'
    work.mkdir(exist_ok=True)
    report_file = work / 'report.json'
    roster = inputs.roster
    stories = tuple(WAVS)
    calibration_story = stories[(stories.index(story) + 1) % len(stories)]
    protocol = {'held_out': story, 'inputs': inputs.fingerprint, 'device': str(device),
                'split_seed': SPLIT_SEED, 'training_seed': SEED,
                'train_participants': [roster[i] for i in train_people],
                'test_participants': [roster[i] for i in test_people],
                'shared_subject_layers': 1, 'epochs': epochs, 'batch': BATCH, 'steps_per_epoch': STEPS,
                'calibration_story': calibration_story, 'calibration_seconds': CAL_SECONDS,
                'calibration_updates': CAL_UPDATES, 'calibration_batch': CAL_BATCH,
                'learning_rate': LR, 'calibration_parameters': 'shared subject matrix only'}
    if report_file.exists():
        old = read_json(report_file)
        if old['protocol'] != protocol or len(old['new_participants']) != len(test_people):
            raise ValueError(f'Invalid existing result: {report_file}')
        print(f'{story}: transfer already complete', flush=True)
        return
    fold = SharedFold(inputs, story, train_people)
    calibration = [(s, t) for s, t in fold.train if s == calibration_story and t + WIN <= RATE * CAL_SECONDS]
    if len(calibration) < CAL_BATCH or story == calibration_story:
        raise ValueError('Insufficient separate calibration segments')
    torch.manual_seed(SEED)
    fold.initialize(device)
    model = BrainEncoder(inputs.xy, 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, foreach=False)
    history, best = training(fold, model, optimizer, work, protocol, epochs)
    model.load_state_dict(best['weights'])
    model.requires_grad_(False)
    model.subject.requires_grad_(True)
    shared = model.subject.detach().clone()
    reader = Retrieval(fold, device, model=model)
    queries = np.arange(len(reader.starts))
    results = []
    for idx in map(int, test_people):
        with torch.no_grad():
            model.subject.copy_(shared)
        before = reader.metrics(reader.scores(idx, queries, model_index=0), queries)
        losses = calibrate(fold, model, idx, calibration)
        after = reader.metrics(reader.scores(idx, queries, model_index=0), queries)
        results.append({'participant': roster[idx], 'unadapted': before, 'calibrated': after,
                        'calibration_first_last_loss': losses})
        print(f'{story}: new listeners scored {len(results)}/{len(test_people)}', flush=True)
    with torch.no_grad():
        model.subject.copy_(shared)
    known = []
    for idx in map(int, train_people):
        metrics = reader.metrics(reader.scores(idx, queries, model_index=0), queries)
        known.append({'participant': roster[idx], **metrics})
    save_checkpoint(work / 'best.pt', {'protocol': protocol, **best,
                                      'input_median': torch.from_numpy(fold.median),
                                      'input_iqr': torch.from_numpy(fold.scale),
                                      'output_mean': torch.from_numpy(fold.y_mean),
                                      'output_scale': torch.from_numpy(fold.y_scale)})
    publish_json(report_file, {'protocol': protocol, 'candidates': len(queries),
                               'calibration_windows': len(calibration), 'history': history,
                               'selected_epoch': best['epoch'], 'new_participants': results,
                               'known_participants': known})
    print(f'{story}: completed transfer and calibration', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', choices=WAVS)
    parser.add_argument('--epochs', type=int, default=TRAIN_EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    print('Transfer ready, waiting for MPS', flush=True)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = requested_device('mps')
        data = Inputs()
        test = np.sort(np.random.default_rng(SPLIT_SEED).choice(len(data.roster), 7, replace=False))
        train = np.setdiff1d(np.arange(len(data.roster)), test)
        for story in [args.held] if args.held else WAVS:
            run(data, story, device, train, test, args.epochs)
            clear_device_cache()
    print('Completed retrained transfer folds', flush=True)


if __name__ == '__main__':
    main()
