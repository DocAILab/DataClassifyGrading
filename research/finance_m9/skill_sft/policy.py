"""Inference policy selected on Val422, using the two released Scale1169 continuations."""
import json
from pathlib import Path

from model import SCALE1169, verify_adapter
from native_assets import B80, ROOT, read

WEIGHTS = {
    "ranker": "3d9ef90410620107f4653a3c6d21195a87353c0e65656ee0a3190e23e7a198a1",
    "stock_trade": "5b3f13c6428842a6b2e816060030283be6ebb3bd3df9e055a14f2f30535a0421",
}


class SkillSFT:
    weights = WEIGHTS

    def __init__(self, validate):
        self.validate = validate

    def call(self, backend, stage, prompt, order, remaining):
        if stage not in ("INFER_CATEGORY", "INFER_CATEGORY_FROM_TOPK"):
            reply, action = backend.call(stage, prompt, sample=False)
            if stage.startswith("SEARCH_STANDARD_"):
                order = json.loads(reply)["option_ids"]
            return reply, action, order, 0

        body = json.loads(prompt[-1]["content"])
        options = {entry["option_id"]: entry for entry in body["candidate_details"]}

        def classify(messages, offered):
            adapter = "stock_trade" if offered == ["C004", "C011"] else None
            return backend.call(stage, messages, sample=False, adapter=adapter)

        if not order or set(order) != set(options) or remaining < 1:
            reply, action = classify(prompt, list(options))
            return reply, action, order, 0

        two = order[:2]
        narrow = {**body, "candidate_details": [options[key] for key in two]}
        content = json.dumps(narrow, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        messages = [*prompt[:-1], {**prompt[-1], "content": content}]
        reply, action = classify(messages, two)
        try:
            native, proof = self.validate(reply, body["evidence_boundary"])
            accepted = json.loads(native)["option_id"] in two and proof["sufficient"] and proof["citations"]
        except (ValueError, TypeError, KeyError):
            accepted = False
        if accepted:
            return reply, action, order, 0
        reply, action = classify(prompt, list(options))
        return reply, action, order, 1


def install(backend):
    from support import load

    if backend.fixed_skill != SCALE1169:
        raise ValueError("The published Skill SFT policy requires the Scale1169 final classifier")
    for name, digest in WEIGHTS.items():
        directory = Path(__file__).parent / "weights" / name
        verify_adapter(directory, digest)
        backend.model.load_adapter(directory, adapter_name=name, is_trainable=False)
    backend.model.eval()
    backend.model.requires_grad_(False)
    backend.rank_adapter = "ranker"
    guard_key = B80 + "/vendor/finance_program_teacher_evidence_20261020_r1/boundary.py"
    guard_path = read(ROOT / "native/files.json")[guard_key]["source"]
    guard = load("skill_sft_evidence_guard", ROOT / guard_path)
    backend.skill_sft = SkillSFT(guard.classification_response)
