"""Compare equal-length pre- and post-onset MEG windows with story holdout."""

import fcntl

import numpy as np
import torch

from brainmagick_mps import publish_json, run_lock_path
from gpu_backend import RidgeAccumulator, requested_device, solve_ridge
from retest_retrieval import OUT
from word_decode import Data, QC, STORIES, metric, ranks, read


RATE = 120
RANGES = {'before': (-78, -18), 'after': (18, 78)}
BINS = 4
ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1., 10.)


class Windows:
    def __init__(self, data):
        self.data = data
        self.starts, self.labels, self.tokens = {}, {}, {}
        for story in STORIES:
            aligned = []
            keep = data.times[story] + RANGES['before'][0] / RATE >= 0
            for person in data.people:
                clock = read(QC / f'{person}_{story}_raw_tsss_mc_trans.json')['alignment']
                first = np.rint((clock['offset_s'] + clock['scale'] * data.times[story]) * RATE).astype(int)
                keep &= ((first + RANGES['before'][0] >= 0)
                         & (first + RANGES['after'][1] <= len(data.src[story, person])))
                aligned.append(first)
            self.starts[story] = np.stack(aligned)[:, keep]
            self.labels[story] = data.labels[story][keep]
            self.tokens[story] = [token for token, valid in zip(data.tokens[story], keep, strict=True) if valid]

    def features(self, condition, story, person, device):
        low, high = RANGES[condition]
        offset = self.starts[story][person, :, None] + np.arange(low, high)
        data = self.data.src[story, self.data.people[person]][offset]
        features = data.reshape(len(data), BINS, -1, len(self.data.channels)).mean(axis=2)
        return torch.as_tensor(features.reshape(len(features), -1) * np.float32(1e12), device=device)


def augment(x):
    return torch.cat((x, torch.ones((len(x), 1), device=x.device)), dim=1)


def accumulate(windows, condition, story, device):
    data = windows.data
    stats = RidgeAccumulator(len(data.channels) * BINS + 1, data.bank.shape[1], device)
    target = torch.as_tensor(data.bank[windows.labels[story]], device=device)
    for person in range(len(data.people)):
        x = windows.features(condition, story, person, device)
        stats.add(augment(x), target)
    return stats.xx, stats.xy


def standardize(gram, cross):
    n = gram[-1, -1]
    mean = gram[-1, :-1] / n
    centered = gram[:-1, :-1] - n * torch.outer(mean, mean)
    scale = (centered.diagonal() / n).clamp_min(1e-12).sqrt()
    norm_xx = torch.zeros_like(gram)
    norm_xx[:-1, :-1] = centered / torch.outer(scale, scale)
    norm_xx[-1, -1] = n
    norm_xy = cross.clone()
    norm_xy[:-1] = (cross[:-1] - mean[:, None] * cross[-1]) / scale[:, None]
    return norm_xx, norm_xy, mean, scale


def fit(norm, alpha):
    xx, xy, mean, scale = norm
    fitted = solve_ridge(xx, xy, alpha * xx[-1, -1])
    w = fitted.clone()
    w[:-1] /= scale[:, None]
    w[-1] -= mean @ w[:-1]
    return w


def validation_mse(weight, gram, cross):
    n = gram[-1, -1]
    # Each target vector has unit L2 norm. Prediction SSE follows from the
    # sufficient statistics, with no access to the final held-out story.
    return (1 + (((gram @ weight) - 2 * cross) * weight).sum() / n).item()


def split_stats(stats, stories):
    return standardize(sum(stats[s][0] for s in stories), sum(stats[s][1] for s in stories))


def choose_weights(stats, train):
    loss = []
    for valid in train:
        model = split_stats(stats, [s for s in train if s != valid])
        loss.append([validation_mse(fit(model, alpha), *stats[valid]) for alpha in ALPHAS])
    errors = np.mean(loss, axis=0)
    alpha = ALPHAS[np.argmin(errors)]
    return fit(split_stats(stats, train), alpha), alpha, errors.tolist()


def score(windows, condition, story, weights, device):
    data = windows.data
    labels = windows.labels[story]
    vocab = np.unique(labels)
    bank = torch.as_tensor(data.bank[vocab], device=device)
    parts, per_person = [], {}
    for i, person in enumerate(data.people):
        predictions = augment(windows.features(condition, story, i, device)) @ weights
        order = ranks(predictions, labels, vocab, bank)
        case = [labels, *order]
        per_person[person] = metric([case])
        parts.append(case)
    return {'overall': metric(parts), 'per_participant': per_person,
            'events_per_person': len(labels), 'candidate_words': len(vocab)}


def prior_only(windows, held):
    bank = windows.data.bank
    training = np.concatenate([windows.labels[s] for s in STORIES if s != held])
    center = bank[training].mean(0)
    target = windows.labels[held]
    prediction = np.broadcast_to(center, (len(target), len(center)))
    return {'overall': metric([(target, *ranks(prediction, target, np.unique(target), bank))])}


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    with run_lock_path(OUT).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = requested_device('mps')
        windows = Windows(Data())
        output = OUT / 'word_timing.json'
        report = {
            'device': str(device), 'sample_rate': RATE, 'windows_samples': RANGES,
            'bins': BINS, 'alphas_per_training_event': ALPHAS,
            'folds': {story: {'prior_only': prior_only(windows, story)} for story in STORIES},
            'token_ids': windows.tokens,
        }
        for condition in RANGES:
            stats = {story: accumulate(windows, condition, story, device) for story in STORIES}
            print(f'{condition}: computed training statistics for four stories', flush=True)
            for story in STORIES:
                train = [s for s in STORIES if s != story]
                weights, alpha, errors = choose_weights(stats, train)
                result = score(windows, condition, story, weights, device)
                report['folds'][story][condition] = {
                    **result, 'selected_alpha': float(alpha), 'validation_mse': errors,
                }
                publish_json(output, report)
                print(f'{condition} {story}: {result["overall"]["token"]}', flush=True)
        print('Matched pre/post test complete', flush=True)


if __name__ == '__main__':
    main()
