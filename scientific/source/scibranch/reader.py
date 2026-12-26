"""A SciBERT backbone for the existing twenty-channel PaperWeft reader."""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import BertModel, BertConfig

from paperweft.reader import Tagger, batch, mixed
from paperweft.tag import TARGETS
from paperweft.windows import CLS, SEP, PAD

from scibranch.provenance import HEADER, DEFAULTS, original, read, require
from scibranch.wordpiece import B_CLS, B_SEP, B_PAD, B_UNK, V, views

ENCODER_SHA="82fb55f8a4886b3151c07208ba08cceee5ac9f47c796e9026c8eafd2ed277787"


class SciEncoder(BertModel):
    """No lexical WordPiece ID collides with the old window sentinels."""

    def __init__(self, config):
        super().__init__(config,add_pooling_layer=False)
        ids=torch.full((max(CLS,SEP,PAD)+1,),B_UNK,dtype=torch.long)
        ids[:V]=torch.arange(V)
        ids[CLS],ids[SEP],ids[PAD]=B_CLS,B_SEP,B_PAD
        self.register_buffer("sentinels",ids,persistent=False)

    def forward(self,input_ids,attention_mask):
        return super().forward(input_ids=self.sentinels[input_ids],
                               attention_mask=attention_mask)


def make_model(base, *, encoder=None, trained=None):
    if (encoder is None)==(trained is None):
        raise ValueError("Choose either a verified encoder or a trained reader")
    cfg=BertConfig.from_json_file(str(original(base,"config.json")))
    cfg._attn_implementation="sdpa"
    net=Tagger(SciEncoder(cfg))
    if encoder is not None:
        manifest=read(encoder/"manifest.json")
        if (any(manifest[k]!=v for k,v in HEADER.items())
                or manifest["converted"]!=ENCODER_SHA or not manifest["roundtrip"]):
            raise ValueError("Unexpected pretrained encoder")
        tensors=load_file(str(require(encoder/"encoder.safetensors",ENCODER_SHA)),device="cpu")
        net.trunk.load_state_dict(tensors,strict=True)
    else:
        meta=read(trained/"checkpoint.json")
        if meta.get("identity")!=HEADER or meta.get("recipe")!=DEFAULTS:
            raise ValueError("Incompatible trained model")
        tensors=load_file(str(require(trained/"reader.safetensors",meta["weights"])),device="cpu")
        if not torch.equal(tensors["balance"],net.balance):
            raise ValueError("Changed task correction")
        net.load_state_dict(tensors,strict=True)
    return net


@torch.inference_mode()
def scores(net,view,*,monitor=None):
    """Keep the original token batching. Poll between every two batches."""
    device=next(net.parameters()).device
    net.eval()
    result=np.full((view.size,TARGETS),np.nan,dtype=np.float32)
    n=DEFAULTS["batch"]
    with mixed(device):
        for i in range(0,len(view.ids),n):
            if monitor is not None and i%(2*n)==0:
                monitor()
            tensors,pos=batch(view,slice(i,i+n),device)
            values=net.probabilities(net(*tensors)).cpu().numpy()
            used=pos>=0
            result[pos[used]]=values[used]
    if not np.isfinite(result).all() or result.min()<0 or result.max()>1:
        raise ValueError("Incomplete word emission")
    return result


def vote(old, extra, weight=1/3):
    if (not 0<=weight<=1 or len(old.shape)!=2 or old.shape[1]!=TARGETS
            or old.shape!=extra.shape or old.dtype!=np.float32 or extra.dtype!=np.float32):
        raise ValueError("Incompatible word votes")
    for a in (old,extra):
        if not np.isfinite(a).all() or a.min()<0 or a.max()>1:
            raise ValueError("Invalid predictions")
    return old*(1-weight)+extra*weight


def predict(base,trained,bare,device,monitor=None):
    if any(set(d)!={"doc_id","sentences"} for d in bare):
        raise ValueError("No article labels or side channels are allowed")
    net=make_model(base,trained=trained).to(device)
    estimates=[scores(net,v,monitor=monitor) for v in views(bare,base)]
    del net
    gc.collect()
    if str(device)=="cuda":
        torch.cuda.empty_cache()
    return np.mean(estimates,axis=0,dtype=np.float32)
