"""Local contextual character tagger for printed Chinese medication instructions."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence,pad_sequence
from transformers import AutoModel,AutoTokenizer
from .metrics import bio_to_entities
from .ner import BIOConstrainedCRF


class ContextEncoder:
    def __init__(self,path,device="cuda"):
        self.device=device
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16).to(device).eval()

    @torch.inference_mode()
    def encode(self,records):
        prompts=[]
        starts=[]
        for row in records:
            text=row["text"]
            context=row.get("before","")[-65:]+"【"+text+"】"+row.get("after","")[:65]
            prefix="药品说明书原文："+context+"\n逐字分析："
            starts.append(len(prefix))
            prompts.append(prefix+text)
        inputs=self.tokenizer(prompts,padding=True,return_offsets_mapping=True,return_tensors="pt")
        ranges=inputs.pop("offset_mapping").tolist()
        output=self.model(**inputs.to(self.device),use_cache=False).last_hidden_state
        features=[]
        for batch,(row,start,mapping) in enumerate(zip(records,starts,ranges)):
            indices=[-1]*len(row["text"])
            for i,(a,b) in enumerate(mapping):
                for j in range(max(a,start),min(b,start+len(indices))):indices[j-start]=i
            if -1 in indices:raise ValueError("Tokenizer lost an original character")
            features.append(output[batch,indices].float().cpu().half())
        return features


class ContextTagger(nn.Module):
    def __init__(self,width,labels):
        super().__init__()
        self.labels=labels
        self.norm=nn.LayerNorm(width)
        self.project=nn.Sequential(nn.Linear(width,192),nn.GELU(),nn.Dropout(.18))
        self.chars=nn.Embedding(8193,32,padding_idx=0)
        self.context=nn.GRU(224,96,batch_first=True,bidirectional=True)
        self.output=nn.Sequential(nn.Dropout(.15),nn.Linear(192,len(labels)))
        self.decoder=BIOConstrainedCRF(labels)
        for param in self.decoder.parameters():
            nn.init.zeros_(param)
            param.requires_grad_(False)

    def forward(self,features,texts):
        device=self.chars.weight.device
        floats=pad_sequence(features,batch_first=True).to(device,torch.float32)
        letters=pad_sequence([torch.tensor([1+ord(c)%8192 for c in t]) for t in texts],batch_first=True).to(device)
        hidden=torch.cat((self.project(self.norm(floats)),self.chars(letters)),dim=-1)
        packed=pack_padded_sequence(hidden,[len(t) for t in texts],batch_first=True,enforce_sorted=False)
        out,_=self.context(packed)
        return self.output(pad_packed_sequence(out,batch_first=True)[0])

    @torch.inference_mode()
    def spans(self,features,texts):
        logits=self(features,texts)
        lengths=torch.tensor([len(t) for t in texts],device=logits.device)
        mask=torch.arange(logits.shape[1],device=logits.device)[None,:]<lengths[:,None]
        paths=self.decoder.decode(logits,mask)
        probs=logits.softmax(dim=-1).cpu()
        result=[]
        for i,text in enumerate(texts):
            tags=[self.labels[t] for t in paths[i]]
            values=probs[i,torch.arange(len(text)),paths[i]]
            spans=[]
            for a,b,label in bio_to_entities(tags):
                spans.append(dict(start=a,end=b,label=label,text=text[a:b],confidence=float(values[a:b].mean())))
            result.append(spans)
        return result
