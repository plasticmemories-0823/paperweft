"""Synthetic checks for the standalone domain-reader extension."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from transformers import BertConfig, BertModel
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer

from paperweft.reader import Tagger, emissions
from paperweft.windows import pack, CLS, SEP, PAD
from scibranch import safety
from scibranch.assets import check_url, validate as file_validate
from scibranch.convert import validate
from scibranch.provenance import WIDTH, unlabelled
from scibranch.reader import SciEncoder, scores, vote, predict
from scibranch.wordpiece import B_CLS, B_SEP, B_PAD, B_UNK, V, encode, validate as valid_table


class TestAssets(unittest.TestCase):
    def test_endpoint_scope(self):
        check_url("https://huggingface.co/model")
        check_url("https://cas-bridge.xethub.hf.co/file")
        for u in ("http://huggingface.co/file","https://huggingface.co.invalid.org/path",
                  "https://other@hf.co/x","https://nothf.co/file"):
            with self.subTest(u=u),self.assertRaises(ValueError):
                check_url(u)

    def test_small_digest(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/"config.json"
            f.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                file_validate(f,{"size":2,"sha256":"0"*64})

    def test_schema(self):
        shape={"a":(3,2)}
        validate({"a":torch.ones((3,2))},shape)
        validate({"a":torch.arange(6,dtype=torch.float32).reshape(2,3).t()},shape)
        for value in (torch.ones((2,3)), torch.ones((3,2),dtype=torch.int32),
                      torch.ones((13,2))[0:3], torch.ones((3,1)).expand(3,2),
                      torch.full((3,2),float("nan"))):
            with self.assertRaises(ValueError):
                validate({"a":value},shape)
        with self.assertRaises(ValueError):
            validate({"a":torch.ones((3,2)),"b":torch.ones(1)},shape)

    def test_guard(self):
        with patch.object(safety,"room",return_value=4321), \
                patch.object(safety,"sample",side_effect=[(75,5000),(73,5000),(67,5000)]), \
                patch.object(safety.time,"sleep"):
            w=safety.Watch("cuda")
            self.assertEqual(w(starting=True),67)
            self.assertEqual(w.peak,75)
            self.assertEqual(w.pauses,2)
        with patch.object(safety,"available",return_value=800):
            with self.assertRaises(MemoryError):
                safety.room(timeout=-1)


class TestReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(564)
        cfg=BertConfig(vocab_size=V,hidden_size=16,intermediate_size=32,
                       num_hidden_layers=1,num_attention_heads=2)
        cfg._attn_implementation="sdpa"
        cls.net=Tagger(SciEncoder(cfg)).eval()

    def test_missing_and_case(self):
        t=Tokenizer(WordPiece({"[UNK]":B_UNK,"atlas":512,"##es":513},unk_token="[UNK]"))
        t.normalizer=BertNormalizer(lowercase=True)
        t.pre_tokenizer=BertPreTokenizer()
        self.assertEqual(dict(encode(["AtlASes","  ","", "Ω"],t)),
                         {"AtlASes":(512,513),"  ":(B_UNK,), "":(B_UNK,), "Ω":(B_UNK,)})
        with self.assertRaises(ValueError):
            dict(encode([None],t))

    def test_exact_encoder_forward(self):
        x=torch.tensor([[CLS,150,179,SEP,151,SEP,PAD]])
        r=torch.tensor([[B_CLS,150,179,B_SEP,151,B_SEP,B_PAD]])
        trunk=self.net.trunk
        self.assertTrue(torch.equal(trunk.sentinels[x],r))
        with torch.inference_mode():
            a=trunk(x,x.ne(PAD)).last_hidden_state
            b=BertModel.forward(trunk,input_ids=r,attention_mask=r.ne(B_PAD)).last_hidden_state
        self.assertTrue(torch.equal(a,b))

    def test_word_alignment(self):
        docs=[{"doc_id":"example","sentences":[["Atlas","River"]*100,[],["Delta"]],
               "ner":[[[0,1,"Dataset"]],[],[]]}]
        vocab={"Atlas":(512,513),"River":(520,), "Delta":(533,)}
        ref=None
        for shift in (0,151):
            v=pack(unlabelled(docs),vocab,length=WIDTH,margin=40,shift=shift)
            valid_table(v,False,201)
            self.assertFalse(v.target.any())
            custom=scores(self.net,v)
            np.testing.assert_array_equal(custom,emissions(self.net,v,6))
            self.assertEqual(custom.shape,(201,20))
            train=pack(docs,vocab,labelled=True,length=WIDTH,margin=40,shift=shift)
            valid_table(train,True,201)
            bits=train.target[train.position>=0]
            if ref is None:
                ref=bits
            np.testing.assert_array_equal(bits,ref)
            with self.assertRaises(ValueError):
                valid_table(train,False,201)

    def test_side_channels(self):
        with self.assertRaises(ValueError):
            predict(None,None,[{"doc_id":"bad","sentences":[["x"]],"ner":[[]]}],"cpu")

    def test_mix(self):
        a=np.zeros((5,20),dtype=np.float32)
        b=np.ones_like(a)
        np.testing.assert_allclose(vote(a,b),1/3)
        for z in (b[:4],b.astype(float),b*1.1,b*np.nan):
            with self.assertRaises(ValueError):
                vote(a,z)


if __name__=="__main__":
    unittest.main()
