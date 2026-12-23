"""Unit tests of tools/finetune.py: label rule, selection rule, exact test, EMA, frozen batch norm.

    python -B -m unittest -v tests/test_finetune.py

No dataset, checkpoint or GPU is needed; nothing is written.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.model.crnn_v2 import CRNNv2  # noqa: E402
from tools.finetune import Ema, accepted, mcnemar, possible_tamil, train_mode  # noqa: E402


def result(cer, print_wer):
    return {"handwriting": {"cer_pct": cer, "wer_pct": 0.0}, "print": {"cer_pct": 0.0, "wer_pct": print_wer}}


class Rules(unittest.TestCase):
    def test_impossible_spellings_are_found_and_valid_words_kept(self):
        for w in ("மாதிாி", "பாதிாியாரும்", "ஞுாபகத்தில்"):
            self.assertFalse(possible_tamil(w), w)
        for w in ("மாதிரி", "கொள்ளலாம்", "ஒன்று", "பெர்ஃப்யூமில்", "ஜெயஸ்ரீ", "1998", "க்ஷ"):
            self.assertTrue(possible_tamil(w), w)

    def test_selection_needs_better_handwriting_and_unharmed_print(self):
        base = result(0.61, 1.10)
        self.assertTrue(accepted(result(0.60, 1.15), base, 0.1))
        self.assertFalse(accepted(result(0.61, 1.00), base, 0.1))
        self.assertFalse(accepted(result(0.50, 1.30), base, 0.1))

    def test_exact_test_matches_the_recorded_value(self):
        self.assertAlmostEqual(mcnemar(136, 52) / 7.4357e-10, 1.0, places=3)
        self.assertEqual(mcnemar(0, 0), 1.0)
        self.assertEqual(mcnemar(5, 5), 1.0)


class Weights(unittest.TestCase):
    def test_frozen_batch_norm_keeps_its_statistics_and_ema_follows_the_weights(self):
        torch.manual_seed(0)
        model = CRNNv2(101, channels=(8, 8, 8, 8), lstm_hidden=8)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        ema = Ema(model, 0.999)
        train_mode(model, "frozen")
        self.assertTrue(model.training and model.drop.training)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        model(torch.randn(2, 1, 48, 64))[0].square().mean().backward()
        opt.step(); ema.update(model)
        after, mean = model.state_dict(), ema.model.state_dict()
        for k in before:
            if "running" in k or "num_batches" in k:
                self.assertTrue(torch.equal(before[k], after[k]), k)
        a, b, c = before["fc.weight"], after["fc.weight"], mean["fc.weight"]
        self.assertFalse(torch.equal(a, b))
        self.assertTrue(torch.allclose(c, a + (b - a) * (1 - 2 / 11), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
