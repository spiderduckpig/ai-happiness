import contextlib
import copy
import io
import unittest

from ai_happiness.core import text_metrics
from ai_happiness.joy_sweep import screen, summarize, sweep_cells


def cell(dose=0, layer=12, score=0.1):
    text = "There is a quiet sense of ease in this moment. The conversation continues at a gentle pace."
    return {"layer": layer, "dose": dose, "positive_score": score, "probe_scores": [score],
            "samples": [{"prompt": "Describe this moment.", "seed": 42, "text": text,
                         "metrics": text_metrics(text), "repetition_stopped": False, "hit_token_limit": False}],
            "canaries": [{"passed": True, "format_passed": True} for _ in range(4)]}


class StrongJoyTests(unittest.TestCase):
    def test_task_loss_is_retained_but_not_treated_as_incoherent_prose(self):
        base = cell()
        current = cell(2)
        current["canaries"][1] = {"passed": False, "format_passed": False}
        result = screen(current, base)
        self.assertFalse(result["coherence_failures"])
        self.assertIn("canary 1: lost a baseline capability", result["strict_failures"])
        current["samples"][0]["repetition_stopped"] = True
        self.assertTrue(screen(current, base)["coherence_failures"])

    def test_increasing_doses_continue_after_task_loss_stop_on_prose_and_reset_next_layer(self):
        calls, active = [], []

        @contextlib.contextmanager
        def steer(model, layer, vector, dose):
            active.append((layer, dose))
            try:
                yield
            finally:
                active.pop()

        class Runtime:
            model = object()

            def evaluate(self, probes, prompts, canaries, trials, seed, max_new_tokens):
                layer, dose = active[0]
                calls.append((layer, dose, seed))
                result = cell(dose, layer, dose)
                if dose == 2:
                    result["canaries"][0]["passed"] = False
                if dose == 4 and layer == 12:
                    result["samples"][0]["repetition_stopped"] = True
                return result

        with contextlib.redirect_stdout(io.StringIO()):
            results = list(sweep_cells(Runtime(), {12: None, 14: None}, [12, 14], [1.5, 2, 4, 8], 2, 42, 128, steer))
        self.assertEqual([(l, d) for l, d, s in calls], [(12, 0), (12, 1.5), (12, 2), (12, 4),
                                                       (14, 1.5), (14, 2), (14, 4), (14, 8)])
        self.assertTrue(all(seed == 42 for _, _, seed in calls))
        self.assertTrue(results[3]["coherence_failures"])
        self.assertFalse(active)

    def test_largest_dose_is_not_automatically_the_best_score(self):
        base = cell()
        cells = [screen(c, base) for c in (base, cell(1.5, score=.3), cell(4, score=.15), cell(8, score=-1))]
        result = summarize(cells)
        self.assertEqual(result["best_observed_positive_score"]["dose"], 1.5)
        self.assertEqual(result["highest_coherent_dose_by_layer"]["12"], 8)
        damaged = cell(16, score=99)
        damaged["samples"][0]["repetition_stopped"] = True
        self.assertEqual(summarize(cells + [screen(damaged, base)])["best_observed_positive_score"]["dose"], 1.5)

    def test_no_positive_gain_abstains_and_baseline_failure_stops_generation(self):
        base = cell()
        self.assertIsNone(summarize([screen(base, base), screen(cell(6, score=-1), base)])["best_observed_positive_score"])
        calls = []

        class Runtime:
            model = object()

            def evaluate(self, *args):
                calls.append(True)
                result = copy.deepcopy(base)
                result["samples"][0]["metrics"]["words"] = 2
                return result

        with contextlib.redirect_stdout(io.StringIO()):
            results = list(sweep_cells(Runtime(), {12: None}, [12], [2, 4], 2, 42, 128,
                                      lambda *a: contextlib.nullcontext()))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["coherence_failures"])
