"""Shared geometry and rendering helpers for MEG sensor maps."""

from study_paths import WORKSPACE

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np


MASK_STYLE = {'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': '#172a39',
              'markeredgewidth': 1.1, 'markersize': 4.2, 'linewidth': 0}


def head_info(participant, story, channels, directory=WORKSPACE / 'cache/MEG_audio_dataset'):
    path = directory / f'{participant}_{story}_raw_tsss_mc_trans.fif'
    info = mne.io.read_info(path, verbose='ERROR')
    if set(channels) & set(info['bads']) or any(c not in info['ch_names'] for c in channels):
        raise ValueError(f'Incompatible MEG channels in {path.name}')
    return mne.pick_info(info, [info['ch_names'].index(c) for c in channels])



def sensor_picks(info):
    mag = mne.pick_types(info, meg='mag')
    grad = mne.pick_types(info, meg='grad')
    names = [name.replace(' ', '') for name in info['ch_names']]
    indices = {name: i for i, name in enumerate(names)}
    paired = np.array([[indices[names[k][:-1]+'2'], indices[names[k][:-1]+'3']] for k in mag])
    if len(mag) != 102 or len(grad) != 204 or set(grad) != set(paired.ravel()):
        raise ValueError('Missing colocated gradiometers')
    return mag, grad, paired


def native_map(ax, values, info, kind='mag', *, vlim, cmap, mask=None, categorical=False,
               sensor_markersize=3.5):
    with plt.rc_context({'axes.edgecolor': '#314558', 'lines.markersize': sensor_markersize}):
        image, _ = mne.viz.plot_topomap(
            values, info, ch_type=kind, vlim=vlim, cmap=cmap, axes=ax, show=False,
            image_interp='nearest' if categorical else 'linear', extrapolate='head',
            contours=0 if categorical else 4, sensors='k.', mask=mask,
            mask_params=MASK_STYLE, res=160,
        )
    return image
