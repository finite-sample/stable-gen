"""Offline regression tests using fixed scores and scripted continuations."""

import math
import unittest
from types import SimpleNamespace

import torch

import deterministic_training_demo as demo
from advanced_extensions import AdvancedDeterministicTrainer


class Tokenizer:
    eos_token_id = pad_token_id = 0

    def encode(self, text, return_tensors=None):
        ids = [1] * len(text)
        return torch.tensor([ids]) if return_tensors else ids

    def decode(self, ids, **kwargs):
        return "A" * len(ids)


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.trainer = demo.DeterministicTrainer(None, None)
        self.scores = torch.tensor([[[3.5, 1.0, 0.0]]])

    def test_gap(self):
        loss = self.trainer.compute_margin_loss(self.scores, torch.tensor([[0]]))
        self.assertEqual(loss.item(), 0)

    def test_mask(self):
        scores = self.scores.repeat(1, 3, 1).requires_grad_()
        labels = torch.tensor([[-100, 1, -100]])
        loss = self.trainer.compute_margin_loss(scores, labels)
        self.assertEqual(loss.item(), 4.5)
        self.assertFalse(torch.autograd.grad(loss, scores)[0][labels == -100].any())

    def test_pairs(self):
        for outputs in ("ABBBBBBBBB", "BBBBBBBBBA"):
            self.assertEqual(demo.agreement(outputs), 36 / 45)
        self.assertEqual(demo.commonprefix(["ABCD", "AB"]), "AB")

    def test_score_per_pair(self):
        scores = self.scores.repeat(2, 1, 1)
        targets = torch.tensor([[0], [1]])
        loss = self.trainer.compute_contrastive_loss(
            scores, scores, targets, targets.flip(0)
        )
        expected = (math.log1p(math.exp(2.5)) + math.log1p(math.exp(-2.5))) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)

    def test_batch(self):
        ds = demo.CanonicalDataset(Tokenizer(), 500)
        self.assertFalse(
            {d["metadata"]["result"] for d in ds.samples} & set(demo.TEST_SUMS)
        )
        batch = ds.collate([ds[0], ds[1]])
        for key in ("target_ids", "negative_ids"):
            for row in batch[key]:
                valid = row[row != -100]
                self.assertEqual(valid[-1], 0)
                self.assertTrue((valid[:-1] == 1).all())

    def test_histories(self):
        calls = []

        def model(ids, **kwargs):
            calls.append(ids.tolist())
            return SimpleNamespace(
                logits=torch.zeros(*ids.shape, 3),
                loss=torch.tensor(0.0),
                hidden_states=[ids],
            )

        ids = torch.tensor([[1, 1, 2, 0]])
        target = torch.tensor([[-100, -100, 2, 0]])
        other = torch.tensor([[1, 1, 1, 2, 0]])
        neg = torch.tensor([[-100, -100, 1, 2, 0]])
        self.trainer.model = model
        _, losses = self.trainer.train_step(ids, target, neg, other)
        self.assertEqual(calls, [ids.tolist(), other.tolist()])
        self.assertAlmostEqual(
            losses["contrastive_loss"], math.log(1 + 1 / 3), places=6
        )
        advanced = AdvancedDeterministicTrainer(model, model, None, {})
        _, losses = advanced.compute_full_loss(
            dict(
                input_ids=ids,
                target_ids=target,
                negative_ids=neg,
                negative_input_ids=other,
            ),
            use_dpo=True,
        )
        self.assertEqual(calls.count(other.tolist()), 3)
        self.assertAlmostEqual(losses["dpo"], math.log(2), places=6)

    def test_evaluation(self):
        draws = []

        class Stub:
            def eval(self):
                pass

            def generate(self, ids, **kwargs):
                processor = kwargs["logits_processor"][0]
                draws.append(processor(ids, torch.zeros(1, 4)))
                return torch.tensor([[1, 1, 2, 0]])

            def __call__(self, ids):
                return SimpleNamespace(
                    logits=torch.tensor(
                        [[[0.0, 0.0], [3.0, 0.0], [4.0, 0.0], [0.0, 0.0]]]
                    )
                )

        evaluator = demo.DeterminismEvaluator(Stub(), Tokenizer(), "cpu")
        for _ in range(2):
            _, result = evaluator.evaluate_determinism(
                ["xx"], num_runs=2, add_noise=True
            )
            self.assertEqual(result["mean_min_margin"], 3)
        self.assertTrue(torch.equal(draws[0], draws[2]))
        self.assertFalse(torch.equal(draws[0], draws[1]))
