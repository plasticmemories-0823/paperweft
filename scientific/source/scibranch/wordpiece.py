"""Use SciBERT's vocabulary while preserving PaperWeft supervision coordinates."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

from paperweft.windows import CLS, SEP, PAD, Pack, pack
from scibranch.assets import digest
from scibranch.provenance import (
    HEADER, WIDTH, MARGIN, VIEWS, SIZE, corpus, original, read, require,
    unlabelled, write,
)

B_PAD, B_UNK, B_CLS, B_SEP, V = 0, 101, 102, 103, 31090


def get_tokenizer(folder):
    path=original(folder,"vocab.txt")
    t=Tokenizer(WordPiece.from_file(str(path),unk_token="[UNK]"))
    t.normalizer=BertNormalizer(clean_text=True,handle_chinese_chars=True,
                                strip_accents=None,lowercase=True)
    t.pre_tokenizer=BertPreTokenizer()
    ids=tuple(t.token_to_id(x) for x in ("[PAD]","[UNK]","[CLS]","[SEP]"))
    if ids!=(B_PAD,B_UNK,B_CLS,B_SEP) or t.get_vocab_size()!=V:
        raise ValueError("SciBERT vocabulary changed")
    return t


def encode(words, tokenizer):
    if any(type(x) is not str for x in words):
        raise ValueError("Only string tokens are accepted")
    rows=tokenizer.encode_batch(words,add_special_tokens=False)
    for word,encoded in zip(words,rows,strict=True):
        pieces=tuple(encoded.ids) or (B_UNK,)
        if not all(0 < y < V for y in pieces):
            raise ValueError("Unexpected lexical token")
        yield word,pieces


def vocabulary(docs, folder):
    t=get_tokenizer(folder)
    mapping={}
    for d in docs:
        tokens=sorted({w for s in d["sentences"] for w in s if w not in mapping})
        for i in range(0,len(tokens),1024):
            mapping.update(encode(tokens[i:i+1024],t))
    return mapping


def views(docs, folder, labelled=False):
    if not labelled and any(set(d)!={"doc_id","sentences"} for d in docs):
        raise ValueError("Pass only IDs and token sequences at inference")
    mapping=vocabulary(docs,folder)
    for shift in VIEWS:
        yield pack(docs,mapping,length=WIDTH,margin=MARGIN,shift=shift,labelled=labelled)


def validate(table, labelled, count):
    table.check(count)
    ids=table.ids
    if (ids.shape[1]!=WIDTH or not np.all(
        ((ids>0)&(ids<V)) | (ids==CLS) | (ids==SEP) | (ids==PAD)
    )):
        raise ValueError("Invalid SciBERT word table")
    lengths=(ids!=PAD).sum(axis=1)
    if (np.any((ids[:,:-1]==PAD) & (ids[:,1:]!=PAD))
            or not np.all(ids[np.arange(len(ids)),lengths-1]==SEP)
            or np.any(ids[:,1:]==CLS)):
        raise ValueError("Wrong special-token sequence")
    used=table.position>=0
    for endpoints in (table.first,table.last):
        if np.any(np.take_along_axis(ids,endpoints,axis=1)[used]>=V):
            raise ValueError("Endpoint falls on a boundary token")
    if bool(table.target.any())!=labelled:
        raise ValueError("Invalid supervision status")
    return table


def prepare(data,base,out):
    out.mkdir(exist_ok=False,parents=True)
    meta={**HEADER,"width":WIDTH,"margin":MARGIN,"shifts":list(VIEWS),"views":{}}
    for split in SIZE:
        train=split=="train"
        docs=corpus(data,split)
        source=docs if train else unlabelled(docs)
        previous=None
        for n,table in enumerate(views(source,base,train)):
            validate(table,train,SIZE[split][1])
            truth=table.target[table.position>=0]
            if previous is not None and not np.array_equal(previous,truth):
                raise ValueError("Labels changed across views")
            previous=truth
            stem=f"{split}-{n}"
            path=out/(stem+".npz")
            table.save(path)
            copy=validate(Pack.load(path),train,table.size)
            if not all(np.array_equal(v,getattr(copy,k))for k,v in vars(table).items()):
                raise ValueError("Window roundtrip mismatch")
            row={"sha256":digest(path),"rows":len(table.ids),"count":table.size,
                 "labelled":train,"paper_count":len(docs),"unknown_pieces_with_context":
                 int((table.ids==B_UNK).sum())}
            meta["views"][stem]=row
            print(stem,row,flush=True)
    write(out/"manifest.json",meta)


def load_windows(root,split):
    train=split=="train"
    count=SIZE[split][1]
    meta=read(root/"manifest.json")
    if (any(meta[k]!=v for k,v in HEADER.items()) or meta["width"]!=WIDTH
            or meta["margin"]!=MARGIN or meta["shifts"]!=list(VIEWS)):
        raise ValueError("Changed word table identity")
    result=[]
    for i in range(2):
        key=f"{split}-{i}"
        row=meta["views"][key]
        item=Pack.load(require(root/(key+".npz"),row["sha256"]))
        validate(item,train,count)
        if (row["count"]!=count or row["paper_count"]!=SIZE[split][0]
                or row["labelled"]!=train or row["rows"]!=len(item.ids)):
            raise ValueError("Changed split size")
        result.append(item)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("data","base","out"):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    prepare(args.data,args.base,args.out)
