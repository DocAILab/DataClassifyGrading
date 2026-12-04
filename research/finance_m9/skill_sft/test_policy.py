import json
import unittest

from skill_sft.policy import SkillSFT


class Classifier:
    def __init__(self):
        self.calls = []

    def call(self, stage, messages, *, sample, adapter):
        offered = json.loads(messages[-1]["content"])["candidate_details"]
        self.calls.append(([o["option_id"] for o in offered], adapter))
        return json.dumps(offered[0]), None


class PolicyTest(unittest.TestCase):
    def classify(self, order, proof, budget=8):
        backend = Classifier()
        details = [{"option_id": key} for key in reversed(order)]
        body = {"candidate_details": details, "evidence_boundary": {}}
        prompt = [{"role": "user", "content": json.dumps(body)}]
        policy = SkillSFT(lambda reply, boundary: (reply, proof))
        result = policy.call(backend, "INFER_CATEGORY", prompt, order, budget)
        self.assertEqual(json.loads(prompt[0]["content"]), body)
        return backend.calls, result[-1]

    def test_order_and_citation_control_the_two_calls(self):
        order = ["C004", "C011", "C001", "C003", "C005"]
        proof = {"sufficient": True, "citations": [{"fact_id": "metadata.field_description"}]}
        self.assertEqual(self.classify(order, proof), ([(order[:2], "stock_trade")], 0))
        reverse = ["C011", "C004", *order[2:]]
        self.assertEqual(self.classify(reverse, proof), ([(reverse[:2], None)], 0))
        full = (order[::-1], None)
        self.assertEqual(self.classify(order, {"sufficient": True, "citations": []}),
                         ([(order[:2], "stock_trade"), full], 1))
        self.assertEqual(self.classify(order, proof, budget=0), ([full], 0))
