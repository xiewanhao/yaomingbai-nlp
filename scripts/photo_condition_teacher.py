"""Offline teacher for condition/administration spans. Keeps literal evidence only."""
import argparse
import json
from pathlib import Path
import re
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from prepare_photo_corpus import read,write


INSTRUCTIONS = """你是药品说明书的中文逐字标注员。为输入中的每行提取用药条件、用药限制、用药人群和给药途径。
每个实体都必须是该行连续原文。保留错字，不补全、不订正。忽略品牌、药名、规格、客服和包装宣传。
COND 指何时或在什么情况下采取用药动作，保留前置的如果、如、若、当和后置的时、后，截止到动作之前。
MODAL 指对使用或停用的要求，保留否定和限制词。购物指导、贮藏温度和药物效应无需标注。
POP 指医生或说明书指定使用、慎用、禁用的人群。疾病限定词要保留，不同并列人群分开。同一长限定不要拆成多段。
ROUTE 指实际给药的途径或操作，例如滴入患眼或局部外用。不标剂量、频次、疗程，不标药品名称中的口服液。
示例：原文“若持续发热或疼痛，可间隔用药。”输出 [1,"COND","若持续发热或疼痛"]。
原文“请将药品放在儿童不能接触的地方。”输出 []。
原文“孕妇及哺乳期妇女应在医师指导下服用。”输出 [1,"POP","孕妇"],[1,"POP","哺乳期妇女"],[1,"MODAL","应在医师指导下服用"]。
严格返回一个 JSON 数组，每项是 [行号,英文类别,原文片段]，没有实体则不添加任何项。不要解释。"""


def parse(answer,rows):
    # Accept both nested JSON and a sequence of JSON triples.
    triples=[]
    decoder=json.JSONDecoder()
    for match in re.finditer(r"\[\s*(?=[\"0-9])",answer):
        try:
            entry,_=decoder.raw_decode(answer[match.start():])
        except ValueError:
            continue
        if isinstance(entry,list) and len(entry)==3:
            triples.append(entry)
    if not triples and answer.strip().strip("`").replace("json","").strip()!="[]":
        return None
    found=[[] for _ in rows]
    for entry in triples:
        if not isinstance(entry,list) or len(entry)!=3:continue
        number,label,value=entry
        if isinstance(number,str) and number.isdecimal():number=int(number)
        if not isinstance(number,int) or not 1<=number<=len(rows) or label not in ("COND","POP","MODAL","ROUTE") or not isinstance(value,str) or not value:continue
        row=rows[number-1]
        for match in re.finditer(re.escape(value),row["text"]):
            a,b=match.span()
            if not any(e["start"]<b and a<e["end"] for e in found[number-1]):
                found[number-1].append(dict(start=a,end=b,label=label,text=value))
    return found


@torch.inference_mode()
def run(args):
    rows=read(args.input)
    if args.limit:rows=rows[:args.limit]
    output=read(args.output) if args.output.exists() else []
    if [(r["id"],r["text"]) for r in rows[:len(output)]] != [(r["id"],r["text"]) for r in output]:
        raise ValueError("Existing teacher output does not match this input")
    if len(output)==len(rows):return
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16).to("cuda").eval()
    for start in range(len(output),len(rows),args.batch_size):
        batch=rows[start:start+args.batch_size]
        prompt="\n".join(f"{i}. {row['text']}" for i,row in enumerate(batch,1))
        messages=[dict(role="system",content=INSTRUCTIONS),dict(role="user",content=prompt)]
        inputs=tokenizer.apply_chat_template(messages,add_generation_prompt=True,return_tensors="pt",return_dict=True).to("cuda")
        gen=model.generate(**inputs,max_new_tokens=768,do_sample=False)
        answer=tokenizer.decode(gen[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        pred=parse(answer,batch)
        for row,entities in zip(batch,pred or [[] for _ in batch]):
            output.append(dict(id=row["id"],text=row["text"],entities=entities,parsed=pred is not None))
        args.output.parent.mkdir(exist_ok=True,parents=True)
        staged=args.output.with_suffix(".pending")
        write(staged,output)
        staged.replace(args.output)
        print(len(output),"/",len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,default=Path("models/base/qwen3-4b-instruct-2507"))
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--batch-size",type=int,default=6)
    run(p.parse_args())
