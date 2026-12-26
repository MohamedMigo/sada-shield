"""Smoke test optional model code with tiny random CPU fixtures and an in-memory vocabulary."""
from pathlib import Path
from tempfile import TemporaryDirectory
import wave

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (BertConfig,BertForSequenceClassification,PreTrainedTokenizerFast,
                          Wav2Vec2Config,Wav2Vec2Model,Wav2Vec2FeatureExtractor)

import training_bundle
from training import data,models,legacy_worker


def check():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    vocab=Tokenizer(WordLevel({"[PAD]":0,"[UNK]":1,"كلمة":2},unk_token="[UNK]"))
    vocab.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=vocab,pad_token="[PAD]",unk_token="[UNK]")
    bert=BertForSequenceClassification(BertConfig(vocab_size=3,hidden_size=8,num_attention_heads=2,
                intermediate_size=16,num_hidden_layers=1,num_labels=2))
    logits=models.fraud_logits(bert,tokenizer,[{"text":"كلمة "*900},{"text":"كلمة"}])
    assert logits.shape==(2,2) and torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
    assert bert.classifier.weight.grad is not None
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        # Compare a resumed training epoch against uninterrupted training with dropout enabled.
        rows=[dict(text="كلمة",split="train",label=label) for label in ("scam","not_scam")]
        opt=torch.optim.AdamW(bert.parameters(),lr=2e-5)
        legacy_worker.fit_epoch(bert,tokenizer,rows,opt,1)
        bert.save_pretrained(folder/"tiny-checkpoint",safe_serialization=True)
        legacy_worker.save_resume(folder/"resume.pt",opt,torch.device("cpu"))
        legacy_worker.fit_epoch(bert,tokenizer,rows,opt,2)
        resumed=BertForSequenceClassification.from_pretrained(folder/"tiny-checkpoint",local_files_only=True)
        next_opt=torch.optim.AdamW(resumed.parameters(),lr=2e-5)
        legacy_worker.restore_resume(folder/"resume.pt",next_opt,torch.device("cpu"))
        legacy_worker.fit_epoch(resumed,tokenizer,rows,next_opt,2)
        assert all(torch.equal(a,b) for a,b in zip(bert.parameters(),resumed.parameters(),strict=True))
        print("PASS: resumed tiny CPU epoch reproduced uninterrupted model parameters.")
        path=folder/"fixture.wav"
        with wave.open(str(path),"wb") as w:
            w.setparams((1,2,8000,0,"NONE",""))
            w.writeframes((np.sin(np.arange(8000)*.1)*2000).astype("<i2").tobytes())
        cfg=Wav2Vec2Config(hidden_size=8,intermediate_size=16,num_hidden_layers=1,num_attention_heads=2,
                conv_dim=(8,8,8),conv_stride=(8,8,5),conv_kernel=(10,10,5),num_conv_pos_embedding_groups=2,
                num_conv_pos_embeddings=8,mask_time_prob=0.)
        encoder=Wav2Vec2Model(cfg).eval().requires_grad_(False)
        features=models.audio_features(encoder,Wav2Vec2FeatureExtractor(),[dict(path=path.name,sha256=data.digest(path))],folder)
        assert features.shape==(1,8) and torch.isfinite(features).all() and not features.requires_grad
        head=torch.nn.Linear(8,2)
        before=head.weight.detach().clone()
        opt=torch.optim.AdamW(head.parameters(),lr=.01)
        torch.nn.functional.cross_entropy(head(features),torch.tensor([1])).backward()
        opt.step()
        assert not torch.equal(before,head.weight) and all(p.grad is None for p in encoder.parameters())
    print("PASS: tiny CPU-only BERT window pooling/backprop and frozen speech encoder/trainable head. No pretrained assets.")


if __name__=="__main__":
    check()
