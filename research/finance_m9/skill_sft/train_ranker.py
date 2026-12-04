"""Continue an installed LoRA on resident training rows with paired evidence."""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer, set_seed


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def train(src, base, incumbent, out, val):
    out.mkdir()
    seed = 20261202
    set_seed(seed)
    rng = random.Random(seed)
    inputs = read(src / "cohort-inputs.json")
    rows = read(src / "encoded-train.json")
    train_meta = {r["source_id"]: r for r in inputs["train"]}
    assert set(train_meta) == {r["source_id"] for r in rows}
    assert set(train_meta).isdisjoint(r["source_id"] for r in read(val)["rows"])
    assert set(train_meta).isdisjoint(r["source_id"] for r in inputs["heldout"])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    bonds, accounts, anchors = [], [], []
    rng.shuffle(rows)
    for row in rows:
        data = train_meta[row["source_id"]]
        label, meta = data["target_option_id"], data["metadata"]
        table, field = meta.get("table_description") or "", meta.get("field_description") or ""
        if label == "C001" and "行情" in table and any(s in field for s in ("价", "收益率", "行情", "成交", "净值")):
            bonds.append((row, label, ("field_description", "table_description")))
        elif label == "C011" and any(s in table for s in ("银联交易", "资金账户", "清分交易", "往来账", "结算账户")):
            accounts.append((row, label, ("table_description",)))
        elif label not in ("C001", "C011"):
            anchors.append(row)
    assert len(bonds) >= 6 and len(accounts) >= len(bonds)
    # Round-robin across transaction tables to avoid overweighting the largest.
    bytable = {}
    for item in accounts:
        table = train_meta[item[0]["source_id"]]["metadata"]["table_description"]
        bytable.setdefault(table, []).append(item)
    accounts = [g[i] for i in range(max(map(len, bytable.values()))) for g in bytable.values() if i < len(g)][:len(bonds)]
    batches, manifest = [], []
    for index, pair in enumerate(zip(bonds, accounts)):
        batch = []
        for row, label, keys in pair:
            for reverse in (False, True):
                messages = [dict(x) for x in row["messages"]]
                payload = json.loads(messages[1]["content"])
                options = sorted((o for o in payload["candidate_details"] if o["option_id"] in ("C001", "C011")), key=lambda o: o["option_id"], reverse=reverse)
                assert len(options) == 2
                payload["candidate_details"] = options
                messages[1]["content"] = dump(payload)
                facts = payload["evidence_boundary"]["facts"]
                cites = []
                for key in keys:
                    fid = "metadata." + key
                    assert facts[fid]["decisive_eligible"]
                    cites.append(dict(fact_id=fid, quote=facts[fid]["value"]))
                response = dict(option_id=label, summary=cites[0]["quote"][:20], support=dict(sufficient=True, citations=cites, missing_evidence=""))
                prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                start = tok(prefix, add_special_tokens=False)["input_ids"]
                answer = tok(dump(response), add_special_tokens=False)["input_ids"]
                assert tok.decode(start+answer,skip_special_tokens=False).endswith(dump(response))
                batch.append((start+answer, len(answer), "citation"))
                manifest.append([row["source_id"],label,keys,reverse])
        for row in anchors[2*index:2*index+2]:
            enc = row["encoded"]
            batch.append((enc["input_ids"],sum(t != -100 for t in enc["labels"]), "anchor"))
            manifest.append([row["source_id"],train_meta[row["source_id"]]["target_option_id"],[],None])
        batches.append(batch)
    (out/"examples.json").write_text(dump(manifest))
    sha = digest(incumbent/"adapter_model.safetensors")
    expected = "0e52b9439b0016b0cad2903392030fca4b501019c7378a3a594b0fb6d1d4faf7"
    assert sha == expected
    m = AutoModelForImageTextToText.from_pretrained(base,local_files_only=True,dtype=torch.bfloat16,device_map={"":0},attn_implementation="sdpa")
    m = PeftModel.from_pretrained(m, incumbent, is_trainable=True)
    loaded = get_peft_model_state_dict(m)
    original = load_file(str(incumbent/"adapter_model.safetensors"))
    assert loaded.keys() == original.keys() and all(torch.equal(t.detach().cpu(),original[k]) for k,t in loaded.items())
    active = [p for p in m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in active) == 3473408
    m.config.use_cache = False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    m.enable_input_require_grads()
    m.train()
    lr = 4e-5
    opt = torch.optim.AdamW(active,lr=lr)
    print("verified parent",sha,"pairs",len(batches),"lr",lr,flush=True)
    for i,batch in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        losses = []
        for tokens,n,kind in batch:
            x = torch.tensor([tokens],device="cuda")
            pred = m(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=n+1).logits[0,:-1].float()
            loss = torch.nn.functional.cross_entropy(pred,x[0,-n:])
            if kind == "citation":
                # Give learning the decision as much weight as the longer JSON evidence.
                output = tok.decode(tokens[-n:],skip_special_tokens=False)
                a = len(tok('{"option_id":"',add_special_tokens=False)["input_ids"])
                b = len(tok(output[:output.index('","summary"')],add_special_tokens=False)["input_ids"])
                assert tok.decode(tokens[-n:][a:b]) in ("C001","C011")
                loss = .5*loss + .5*torch.nn.functional.cross_entropy(pred[a:b],x[0,-n:][a:b])
            assert torch.isfinite(loss)
            (loss/len(batch)).backward()
            losses.append(float(loss.detach()))
        norm = float(torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True))
        assert math.isfinite(norm) and norm > 0
        opt.step()
        print(dump(dict(step=i+1,loss=sum(losses)/len(losses),grad_norm=norm)),flush=True)
    final = out/"adapter-final"
    m.save_pretrained(final)
    updated = load_file(str(final/"adapter_model.safetensors"))
    assert original.keys()==updated.keys() and all(torch.isfinite(t).all() for t in updated.values())
    changed = sum(not torch.equal(t,original[k]) for k,t in updated.items())
    assert changed > 0
    receipt = dict(component="skill",base_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",sha256=digest(final/"adapter_model.safetensors"),parent_sha256=sha,verified_loaded_tensors=len(original),changed_tensors=changed,updates=len(batches),training_presentations=len(manifest),unique_fields=len({r[0] for r in manifest}),data_sha256=digest(out/"examples.json"),lr=lr)
    (final/"sft.json").write_text(dump(receipt))
    print(dump(receipt),flush=True)


if __name__=="__main__":
    train(*map(Path,sys.argv[1:]))
