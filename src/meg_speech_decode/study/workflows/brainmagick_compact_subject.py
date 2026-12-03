"""Evaluate a shared subject transform with rank-16 corrections in BrainMagick."""

from study_paths import clear_device_cache

import argparse

import numpy as np
import torch

from brainmagick_content import OUT as BASE, ContentFold, source_trials
from brainmagick_mps import BrainEncoder, Inputs, ROOT, publish_json, read_json, save_checkpoint
from brainmagick_word_finetune import MODES, OUT as TUNING, evaluate
from gpu_backend import requested_device
from linguistic_brainmagick_probe import checkpoint
from linguistic_inputs import BIRCH_TRAIN, STORIES
from retest_phone_qc import sha
from retest_retrieval import Retrieval


OUT=ROOT/'brainmagick_architecture'
RANK=16
FACTOR_NAMES=('shared_subject','left_subject','right_subject')


def factors(weights, rank=RANK):
    shared=weights.mean(0)
    u,s,v=torch.linalg.svd(weights-shared,full_matrices=False)
    scale=s[:,:rank].sqrt()
    return shared,u[:,:,:rank]*scale[:,None,:],scale[:,:,None]*v[:,:rank]


class CompactBrainEncoder(BrainEncoder):
    def __init__(self, data, state):
        super().__init__(data.xy,len(data.roster))
        del self.subject
        values=factors(state['subject']) if 'subject' in state else tuple(state[n] for n in FACTOR_NAMES)
        if values[1].shape[0]!=len(data.roster) or values[2].shape[0]!=len(data.roster):
            raise ValueError('Compact subject factors do not match the listener roster')
        for name,v in zip(FACTOR_NAMES,values,strict=True):
            self.register_buffer(name,v)
        parameters={k:v for k,v in state.items() if not k.startswith(('phone.','traits.')) and k!='subject'}
        parameters.update(zip(FACTOR_NAMES,values,strict=True))
        self.load_state_dict(parameters)

    def encode(self,x,person):
        if self.training:
            raise ValueError('The compact checkpoint is evaluated without retraining')
        x=self.stem((self.merge@self.basis.T).softmax(1)@x)
        common=self.shared_subject@x
        individual=torch.bmm(self.left_subject[person],torch.bmm(self.right_subject[person],x))
        x=common+individual
        for i,layer in enumerate(self.layers):
            y=layer(x)
            x=y+x if y.shape==x.shape else y
            if str(i) in self.gates:
                x=self.gates[str(i)](x)
        return x


def fitted_checkpoint(story):
    run={mode:read_json(TUNING/story/mode/'training.json') for mode in MODES}
    scores={mode:max(row['selection_score'] for row in run[mode]['history']) for mode in MODES}
    chosen=max(MODES,key=scores.__getitem__)
    path=TUNING/story/chosen/'best.pt'
    if sha(path)!=run[chosen]['weights_sha256']:
        raise ValueError(f'The validation-selected weights changed for {story}')
    return path,chosen


def run(stories, after_finetuning=False):
    torch.set_num_threads(2)
    device=requested_device('mps')
    inputs=Inputs()
    trials,tracks,_,annotation_hash,_=source_trials(inputs)
    expected=read_json(BASE/'dataset.json')
    if expected['protocol']['inputs']!=inputs.fingerprint or expected['test_trials']!={s:[list(r) for r in trials[s]] for s in STORIES}:
        raise ValueError('Compact evaluation must use the same held-out data')
    forms={(s,i):w for rows in trials.values() for s,i,w in rows}
    for s in stories:
        path,selected=fitted_checkpoint(s) if after_finetuning else (checkpoint(s),None)
        out=OUT/s/('compact_after_finetuning' if after_finetuning else 'compact_subject')
        out.mkdir(parents=True,exist_ok=True)
        result_path=out/'comparison.json'
        model_path=out/'rank16.pt'
        signature={'original_sha256':sha(path),'rank':RANK,'data':inputs.fingerprint,
                   'annotations_sha256':annotation_hash,'participants':inputs.roster}
        if after_finetuning:
            signature['validation_selected_tuning']=selected
        if result_path.exists():
            old=read_json(result_path)
            if old['protocol']!=signature or old['weights_sha256']!=sha(model_path):
                raise ValueError(f'Incompatible compression result in {s}')
            continue
        stored=torch.load(path,map_location='cpu',weights_only=True)
        core=CompactBrainEncoder(inputs,stored['model']).to(device).eval()
        fold=ContentFold(inputs,s,trials,tracks)
        reader=Retrieval(fold,device,path)
        scores=evaluate(fold,reader,core,forms)
        trainable=stored['model']['subject'].numel()
        compressed=sum(getattr(core,key).numel() for key in FACTOR_NAMES)
        save_checkpoint(model_path,{'protocol':signature,'model':{k:v.cpu() for k,v in core.state_dict().items()},
                                    'normalization':{k:stored[k] for k in ('input_median','input_iqr','output_mean','output_scale')}})
        publish_json(result_path,{'protocol':signature,'weights_sha256':sha(model_path),'subject_original':trainable,
                                  'subject_compact':compressed,'test':scores})
        print(f'{s}: compact subject-layer top10 '
              f'{100*np.mean([r["words_balanced_top10"] for r in scores["people"].values()]):.2f}%',flush=True)
        del core,reader
        clear_device_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--held',nargs='+',choices=STORIES,default=list(BIRCH_TRAIN))
    parser.add_argument('--after-finetuning',action='store_true')
    args=parser.parse_args()
    run(args.held,args.after_finetuning)
