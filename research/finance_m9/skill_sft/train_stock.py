"""Continue the original final classifier on a balanced, two-order stock/trade task."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

def read(p):
    return json.loads(p.read_bytes())
def dump(x):
    return json.dumps(x,ensure_ascii=False,separators=(",",":"))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def choose(src):
    rows=read(src/"cohort-inputs.json")["train"]
    groups=defaultdict(list)
    terms=("证券","股东","佣金","印花税","过户费","证管费","清算")
    for r in sorted(rows,key=lambda r: hashlib.sha256(("decision-sft1"+r["source_id"]).encode()).digest()):
        m=r["metadata"]; field=m.get("field_description") or ""; table=m.get("table_description") or ""
        if r["target_option_id"]=="C004":
            term=next((t for t in terms if t in field),None)
            if term: groups["stock",term].append(r)
        elif r["target_option_id"]=="C011" and table in ("银联交易记录","资金账户信息表","结算账户信息表","往来账明细表","清分交易表") and field:
            groups["trade",table].append(r)
    def balanced(side):
        pools=[groups[k] for k in sorted(groups) if k[0]==side]
        out=[]; seen=set()
        for i in range(max(map(len,pools))):
            for pool in pools:
                if i<len(pool):
                    field=pool[i]["metadata"]["field_description"]
                    if field not in seen:
                        out.append(pool[i]);seen.add(field)
        assert len(out)>=16
        return out[:16]
    return list(zip(balanced("stock"),balanced("trade")))

def main(src,base,parent,out):
    import torch
    from transformers import AutoModelForImageTextToText,AutoTokenizer,set_seed
    from peft import PeftModel,get_peft_model_state_dict
    from safetensors.torch import load_file
    out.mkdir();set_seed(20261202)
    ids=choose(src)
    source={r["source_id"]:r for r in read(src/"encoded-train.json")}
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    batches=[];manifest=[]
    for pair in ids:
        batch=[]
        for row in pair:
            sid=row["source_id"];label=row["target_option_id"]
            for reverse in (False,True):
                msgs=[dict(m) for m in source[sid]["messages"]]
                body=json.loads(msgs[-1]["content"])
                options=[o for o in body["candidate_details"] if o["option_id"] in ("C004","C011")]
                assert len(options)==2
                body["candidate_details"]=sorted(options,key=lambda o:o["option_id"],reverse=reverse)
                msgs[-1]["content"]=dump(body)
                facts=body["evidence_boundary"]["facts"]
                keys=["metadata.field_description","metadata.table_description"]
                assert all(facts[k]["decisive_eligible"] and facts[k]["value"] for k in keys)
                citations=[dict(fact_id=k,quote=facts[k]["value"]) for k in keys]
                reply=dump(dict(option_id=label,summary=citations[0]["quote"][:24],support=dict(sufficient=True,citations=citations,missing_evidence="")))
                prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
                enc=lambda s:tok(s,add_special_tokens=False)["input_ids"]
                prefix,answer=enc(prompt),enc(reply)
                a=len(enc('{"option_id":"')); b=len(enc(reply.split('","summary"')[0]))
                assert tok.decode(answer[a:b])==label
                batch.append((prefix+answer,len(answer),a,b))
                manifest.append([sid,label,reverse,keys])
        batches.append(batch)
    (out/"examples.json").write_text(dump(manifest))
    assert sha(parent/"adapter_model.safetensors")=="0e52b9439b0016b0cad2903392030fca4b501019c7378a3a594b0fb6d1d4faf7"
    m=AutoModelForImageTextToText.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    m=PeftModel.from_pretrained(m,parent,is_trainable=True)
    original=load_file(str(parent/"adapter_model.safetensors"))
    loaded=get_peft_model_state_dict(m)
    assert loaded.keys()==original.keys() and all(torch.equal(v.cpu(),original[k]) for k,v in loaded.items())
    params=[p for p in m.parameters() if p.requires_grad]
    m.config.use_cache=False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    m.enable_input_require_grads();m.train()
    opt=torch.optim.AdamW(params,lr=2e-5)
    random.Random(6251).shuffle(batches)
    for step,batch in enumerate(batches,1):
        opt.zero_grad(set_to_none=True);losses=[]
        for tokens,n,a,b in batch:
            x=torch.tensor([tokens],device="cuda"); target=x[0,-n:]
            pred=m(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=n+1).logits[0,:-1].float()
            ce=torch.nn.functional.cross_entropy
            loss=.5*ce(pred,target)+.5*ce(pred[a:b],target[a:b])
            (loss/len(batch)).backward();losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        print(step,sum(losses)/len(losses),flush=True)
    dest=out/"adapter-final";m.save_pretrained(dest)
    trained=load_file(str(dest/"adapter_model.safetensors"))
    assert trained.keys()==original.keys() and all(torch.isfinite(v).all() for v in trained.values())
    changed=sum(not torch.equal(v,original[k]) for k,v in trained.items())
    assert changed>0
    receipt=dict(component="skill",base_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",parent_sha256=sha(parent/"adapter_model.safetensors"),sha256=sha(dest/"adapter_model.safetensors"),updates=len(batches),fields=len(set(r[0] for r in manifest)),presentations=len(manifest),changed=changed,data_sha256=sha(out/"examples.json"))
    (dest/"sft.json").write_text(dump(receipt));print(receipt,flush=True)
if __name__=="__main__": main(*map(Path,sys.argv[1:]))
