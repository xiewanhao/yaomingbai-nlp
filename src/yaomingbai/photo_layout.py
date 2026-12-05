"""Recover spans broken by neighbouring OCR boxes, keeping original offsets."""
import re


def join_positions(text,lines):
    breaks=set()
    for left,right in zip(lines,lines[1:]):
        end=left["end"]
        if end!=right["start"]-1 or not 0<end<len(text) or text[end]!="\n":continue
        x1,y1,x2,y2=left["box"]
        l,t,r,b=right["box"]
        h=max(y2-y1,b-t)
        overlap=max(0,min(x2,r)-max(x1,l))
        if h<=0 or not -.35*h<=t-y2<=1.1*h or overlap<.45*min(x2-x1,r-l):continue
        if re.search(r"[。；;！？!?：:】）)]$",text[left["start"]:end]) or text[right["start"]:].startswith(("【","[")):continue
        breaks.add(end)
    return breaks


def layout_entities(text,lines,predictor,entities):
    breaks=join_positions(text,lines)
    if not breaks:return entities
    offsets=[i for i in range(len(text)) if i not in breaks]
    model_text="".join(text[i] for i in offsets)
    result=list(entities)
    for entity in predictor.predict(model_text)["entities"]:
        a,b=offsets[entity["start"]],offsets[entity["end"]-1]+1
        if not any(a<j<b for j in breaks):continue
        overlaps=[e for e in result if e["start"]<b and a<e["end"]]
        if any(e["start"]<a or e["end"]>b or e["label"]!=entity["label"] for e in overlaps):continue
        result=[e for e in result if e not in overlaps]
        result.append(dict(start=a,end=b,label=entity["label"],text=text[a:b]))
    return sorted(result,key=lambda e:e["start"])
