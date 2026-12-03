"""Compare aligned and displaced calibration for held-out MEG listeners."""

from study_paths import clear_device_cache

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_content import source_trials
from brainmagick_mps import RATE, WIN, Inputs, publish_json, read_json, scores
from followup_transfer import CAL_BATCH, CAL_SECONDS, CAL_UPDATES, LR, SPLIT_SEED, calibrate
from gpu_backend import requested_device
from linguistic_inputs import BIRCH_TRAIN
from meg_portable_transfer import Context, OUT as PRIOR, compact, predicted, restore
from retest_phone_qc import sha


OUT = PRIOR / 'controls'
MODES = ('unadapted','meg_only','synchronized','shifted')


def absent_audio_norm(fold, person, windows):
    raw = fold.raw_x(windows,np.full(len(windows),person,dtype=np.int64))
    q1, median, q3 = np.quantile(raw.transpose(1,0,2).reshape(raw.shape[1],-1),
                                  (.25,.50,.75),axis=1).astype(np.float32)
    return median,(q3-q1).clip(1e-18)


def calibrate_shifted(fold, model, person, windows, audio):
    model.eval()
    optimizer = torch.optim.Adam([model.subject],lr=LR,foreach=False)
    rng = np.random.default_rng(SPLIT_SEED)
    people = np.full(CAL_BATCH,person,dtype=np.int64)
    labels = torch.arange(CAL_BATCH,device=fold.device)
    losses = []
    for _ in range(CAL_UPDATES):
        idx = rng.choice(len(windows),CAL_BATCH,replace=False)
        x = fold.x([windows[i] for i in idx],people)
        y = fold.y([audio[i] for i in idx])
        loss = F.cross_entropy(scores(model(x,torch.zeros_like(labels)),y),labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    if not np.isfinite(losses).all():
        raise ValueError(f'{fold.held}: shifted calibration loss failed')
    return [float(np.mean(losses[:8])),float(np.mean(losses[-8:]))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held', nargs='+', choices=BIRCH_TRAIN, default=list(BIRCH_TRAIN))
    parser.add_argument('--prior', type=Path, default=PRIOR)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = requested_device('mps')
    inputs = Inputs()
    trials, _, _, annotations, phones = source_trials(inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    for held in args.held:
        prior = read_json(args.prior/f'{held}.json')
        fold, model, known, novel, calibration_story, source = restore(inputs,held,device)
        test = trials[held]
        bank = Context(fold,test,novel)
        rows = [(s,t) for s,t,_ in test]
        windows = [(s,t) for s,t in fold.train if s==calibration_story and t+WIN<=RATE*CAL_SECONDS]
        if len(windows)<CAL_BATCH:
            raise ValueError(f'{held}: no usable minutes of calibration')
        shifted = windows[len(windows)//2:]+windows[:len(windows)//2]
        delay = min(abs(t-u)/RATE for (_,t),(_,u) in zip(windows,shifted,strict=True))
        if delay < 12:
            raise ValueError(f'{held}: shifted windows overlap or are too close')
        original = model.subject.detach().clone()
        original_norm = fold.median,fold.scale
        result, losses = {}, {}
        for person in novel:
            name = inputs.roster[person]
            result[name],losses[name] = {},{}
            for mode in MODES:
                with torch.no_grad():
                    model.subject.copy_(original)
                fold.median,fold.scale = original_norm
                if mode=='meg_only':
                    fold.median,fold.scale = absent_audio_norm(fold,person,windows)
                if mode=='synchronized':
                    losses[name][mode] = calibrate(fold,model,person,windows)
                elif mode=='shifted':
                    losses[name][mode] = calibrate_shifted(fold,model,person,windows,shifted)
                with torch.inference_mode():
                    value = bank.score(model,person,predicted(fold,model,rows,person,compact))
                if mode in ('unadapted','synchronized'):
                    key = 'no_calibration' if mode=='unadapted' else 'calibration_60s'
                    known_values = prior['results'][name][key]['waveform_available']
                    for length, task in value.items():
                        for k, v in task.items():
                            np.testing.assert_allclose(v,known_values[length][k],atol=2e-5,rtol=0)
                result[name][mode] = value
            print(f'{held}: calibration controls for {len(result)}/{len(novel)} listeners',flush=True)
        publish_json(args.output/f'calibration_{held}.json',{'input':inputs.fingerprint,'phones':phones[held],
                     'selection':annotations,'weights':sha(source),'prior':sha(args.prior/f'{held}.json'),
                     'calibration_story':calibration_story,'calibration_seconds':CAL_SECONDS,
                     'calibration_windows':len(windows),'minimum_shift_seconds':delay,'modes':MODES,
                     'training_listeners':len(known),'test_windows':len(test),'losses':losses,'people':result})
        del model,bank,fold
        clear_device_cache()


if __name__ == '__main__':
    main()
