"""Compute left-context Russian word surprisal locally using a pinned ruGPT model."""

from study_paths import WORKSPACE

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brainmagick_mps import publish_json
from linguistic_inputs import OUT, STORIES, corpus
from retest_phone_qc import sha


MODEL_ID = 'ai-forever/rugpt3small_based_on_gpt2'
REVISION = '0dc3542988c6f6475797ce6d019dce7cb0081e86'
CACHE = WORKSPACE / 'models/rugpt3-small'
CONTEXT, STRIDE = 256, 64


def offsets(words, tokenizer):
    ends = np.cumsum([len(w)+1 for w in words])-1
    starts = np.r_[0,ends[:-1]+1]
    seq = ' '.join(words)
    tokens = tokenizer(seq,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
    if len(seq)!=int(ends[-1]):
        raise ValueError('Word spans disagree with the actual transcript')
    indices = []
    for a,b in tokens['offset_mapping']:
        if b<=a:
            raise ValueError('Tokenizer returned an empty text span')
        ix = int(np.searchsorted(ends,b-1,side='right'))
        if ix>=len(starts) or a<starts[ix]-1 or b>ends[ix]:
            raise ValueError(f'Subword crosses two words near {seq[max(0,a-10):b+10]}')
        indices.append(ix)
    if np.any(np.diff(indices)<0) or len(set(indices))!=len(words):
        raise ValueError('Tokenizer did not account for every spoken word')
    return tokens['input_ids'], np.array(indices)


@torch.inference_mode()
def probabilities(net,ids,bos):
    stream = torch.tensor([bos,*ids],dtype=torch.long)
    output = np.empty(len(ids),dtype=np.float32)
    for start in range(0,len(ids),STRIDE):
        stop = min(len(ids),start+STRIDE)
        offset = max(0,start-CONTEXT)
        logits = net(stream[offset:stop][None],use_cache=False).logits[0]
        # Position i predicts token i+1. Causal attention restricts every prediction to its prefix.
        selected = logits[start-offset:stop-offset]
        logp = -F.cross_entropy(selected,stream[start+1:stop+1],reduction='none') / np.log(2)
        output[start:stop] = logp.float().numpy()
    return -output


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    data,hashes = corpus()
    t = AutoTokenizer.from_pretrained(CACHE,local_files_only=True,trust_remote_code=False,use_fast=True)
    net = AutoModelForCausalLM.from_pretrained(CACHE,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
    verify = next(iter(data.values()))[:8]
    probe = [w['word'] for w in verify]
    ids,_ = offsets(probe,t)
    more,_ = offsets(probe+['продолжение','истории'],t)
    if more[:len(ids)]!=ids or not np.allclose(probabilities(net,ids,t.bos_token_id),
                                                probabilities(net,more,t.bos_token_id)[:len(ids)],atol=1e-4,rtol=1e-5):
        raise ValueError('Causal prefix scoring failed its suffix invariance check')
    out = {}
    for s in STORIES:
        units = data[s]
        ids,owners = offsets([r['word'] for r in units],t)
        bits = probabilities(net,ids,t.bos_token_id)
        if not np.isfinite(bits).all() or np.any(bits<0):
            raise ValueError(f'Invalid word probabilities for {s}')
        totals,counts = np.bincount(owners,weights=bits),np.bincount(owners)
        out[s] = {'tokens':[w['idx'] for w in units],'surprisal_bits':totals.tolist(),'subword_counts':counts.tolist()}
        print(f'{s}: {len(units)} spoken words, {len(ids)} subword tokens, contextual bits median {np.median(totals):.2f}',flush=True)
    publish_json(OUT/'surprisal.json',{'model':MODEL_ID,'revision':REVISION,'weights_sha256':sha(CACHE/'model.safetensors'),
                                     'phoneme_sources':hashes,'base_context_subwords':CONTEXT,'scoring_chunk':STRIDE,
                                     'maximum_preceding_subwords':CONTEXT+STRIDE-1,'direction':'past_only',
                                     'transcript':'the aligned spoken words joined by spaces','stories':out})


if __name__=='__main__':
    main()
