"""Verify the official model and convert only its encoder to safetensors."""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import BertConfig, BertModel

from scibranch.assets import digest
from scibranch.provenance import HEADER, original, write

OTHER = {
    "bert.pooler.dense.weight": (768,768),
    "bert.pooler.dense.bias": (768,),
    "cls.predictions.bias": (31090,),
    "cls.predictions.transform.dense.weight": (768,768),
    "cls.predictions.transform.dense.bias": (768,),
    "cls.predictions.transform.LayerNorm.weight": (768,),
    "cls.predictions.transform.LayerNorm.bias": (768,),
    "cls.predictions.decoder.weight": (31090,768),
    "cls.predictions.decoder.bias": (31090,),
    "cls.seq_relationship.weight": (2,768),
    "cls.seq_relationship.bias": (2,),
}


def validate(state, expected):
    if type(state) not in (dict,collections.OrderedDict) or set(state)!=set(expected):
        raise ValueError("Weight key mismatch")
    for name,shape in expected.items():
        v=state[name]
        if (type(v) is not torch.Tensor or v.device.type!="cpu" or v.dtype!=torch.float32
                or tuple(v.shape)!=tuple(shape) or v.layout != torch.strided
                or v.storage_offset() != 0
                or v.untyped_storage().nbytes() != v.numel() * v.element_size()
                or not (v.is_contiguous() or (v.ndim == 2 and v.t().is_contiguous()))
                or not torch.isfinite(v).all().item()):
            raise ValueError(f"Invalid parameter {name}")


def convert(folder, dest):
    torch.set_num_threads(1)
    if dest.exists():
        raise FileExistsError(dest)
    config=BertConfig.from_json_file(str(original(folder,"config.json")))
    original(folder,"vocab.txt")
    with torch.device("meta"):
        scaffold=BertModel(config,add_pooling_layer=False)
    encoder={"bert."+k:tuple(v.shape) for k,v in scaffold.state_dict().items()}
    if len(encoder)!=197:
        raise ValueError("Unexpected BERT architecture")
    path=original(folder,"pytorch_model.bin")
    state=torch.load(path,weights_only=True,map_location="cpu")
    validate(state,encoder|OTHER)
    if not torch.equal(state["bert.embeddings.word_embeddings.weight"],
                       state["cls.predictions.decoder.weight"]):
        raise ValueError("Expected tied decoder weight")
    if not torch.equal(state["cls.predictions.bias"],state["cls.predictions.decoder.bias"]):
        raise ValueError("Expected tied decoder bias")
    # The original conversion stored 74 dense matrices in column-major order.
    # Keep their indices and values unchanged. Only storage order is normalized.
    colwise=sum(not v.is_contiguous() for v in state.values())
    if colwise!=74:
        raise ValueError("Unexpected matrix layout")
    selected={k[5:]:state[k].contiguous() for k in sorted(encoder)}
    dest.mkdir(parents=True)
    out=dest/"encoder.safetensors"
    save_file(selected,str(out))
    with safe_open(out,framework="pt",device="cpu") as result:
        if set(result.keys())!=set(selected):
            raise ValueError("Wrong conversion keys")
        for k,t in selected.items():
            if not torch.equal(result.get_tensor(k),state["bert."+k]):
                raise ValueError(k)
    info={**HEADER, "converted":digest(out),"all_fp32_finite":True,
          "inputs":len(state),"column_major":colwise,"encoder_tensors":len(selected),"omitted":sorted(OTHER),
          "parameters":sum(v.numel() for v in selected.values()),"roundtrip":True}
    write(dest/"manifest.json",info)
    print("Verified",len(state),"parameter tensors. Stored",len(selected),info["converted"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("base",type=Path)
    parser.add_argument("encoder",type=Path)
    args=parser.parse_args()
    convert(args.base,args.encoder)
