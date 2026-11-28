import inspect
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flsim import selectors
from flsim.data import ROOT, load_availability, load_images, load_split, validate_inputs
from flsim.metrics import absence_segments, coverage_metrics, mechanism_metrics, model_metrics, staleness_history
from flsim.report import generate_report
from flsim.runner import ExperimentRunner, grid_configs, is_complete, make_config, read_jsonl, run_folder


class SelectorTests(unittest.TestCase):
    def test_information_boundary(self):
        source = inspect.getsource(selectors.Selector)
        for forbidden in ("rare_classes", "rare_of_client", "avail_group", "availability"):
            self.assertNotIn(forbidden, source)
        with self.assertRaises(ValueError):
            selectors.make_selector("ours", 4, 2, 0, 1, oracle_counts=np.ones((4, 2)))

    def test_history_changes_preference_and_resets(self):
        ours = selectors.Selector(2, 2, 0, 1, "ours", window=10)
        greedy = selectors.Selector(2, 2, 0, 1, "coverage_greedy", window=1)
        hist = np.eye(2, dtype=int)
        for selector in (ours, greedy):
            selector.observe(0, [0, 1], hist)
            for t in range(1, 5):
                selector.observe(t, [0], hist[[0]])
        self.assertEqual(ours.staleness.tolist(), [0, 4])
        self.assertEqual(ours.select(5, [0, 1], 1).tolist(), [1])
        ours.observe(5, [1], hist[[1]])
        self.assertEqual(ours.staleness.tolist(), [1, 0])

    def test_round_union_not_double_counted(self):
        selector = selectors.Selector(3, 3, 2, 2, "ours", 10)
        selector.observe(0, [0, 1, 2], np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]]))
        chosen = selector.select(10, [0, 1, 2], 2)
        self.assertIn(2, chosen)

    def test_warmup_and_post_warmup_exploration(self):
        selector = selectors.Selector(6, 2, 1, 2, "ours")
        for t in range(3):
            chosen = selector.select(t, np.arange(6), 2)
            self.assertTrue((~selector.known[chosen]).all())
            selector.observe(t, chosen, np.ones((2, 2), dtype=int))
        self.assertTrue(selector.known.all())
        partial = selectors.Selector(6, 2, 1, 2, "ours")
        partial.observe(0, [0, 1], np.ones((2, 2)))
        chosen = partial.select(5, [0, 1, 2, 3], 2)
        self.assertTrue(any(client in [2, 3] for client in chosen))

    def test_w1_exact_equivalence_all_traces(self):
        for dataset in ("cifar10", "fashion_mnist"):
            _, arrays = load_split(dataset, "rare_h05_seed0")
            for mode in ("always", "random30", "periodic", "rare_low"):
                first = selectors.Selector(100, 10, 0, 3, "coverage_greedy", 1)
                second = selectors.Selector(100, 10, 0, 3, "ours", 1)
                for t, online in enumerate(load_availability(dataset, "rare_h05_seed0", mode)):
                    chosen = first.select(t, np.flatnonzero(online), 3)
                    np.testing.assert_array_equal(chosen, second.select(t, np.flatnonzero(online), 3))
                    for selector in (first, second):
                        selector.observe(t, chosen, arrays["counts"][chosen])

    def test_budget_empty_and_oracle_balance(self):
        for method in selectors.METHODS:
            counts = np.eye(3, dtype=int)
            kwargs = {"oracle_counts": counts} if method == "class_balance_oracle" else {}
            selector = selectors.make_selector(method, 3, 3, 0, 2, **kwargs)
            self.assertEqual(len(selector.select(0, [], 2)), 0)
            selector.observe(0, [], np.empty((0, 3)))
            self.assertEqual(selector.select(1, [1], 2).tolist(), [1])
            self.assertEqual(len(set(selector.select(2, [0, 1, 2], 2))), 2)
        oracle = selectors.ClassBalanceOracle(np.array([[100, 0], [0, 100], [90, 10]]), 0, 2)
        self.assertEqual(set(oracle.select(0, [0, 1, 2], 2)), {1, 2})


class MetricTests(unittest.TestCase):
    def test_absent_segments_and_staleness(self):
        self.assertEqual(absence_segments([0, 0, 1, 0, 1, 0, 0, 0]).tolist(), [2, 1, 3])
        self.assertEqual(absence_segments([1, 1]).tolist(), [])
        self.assertEqual(absence_segments([0, 0]).tolist(), [2])
        self.assertEqual(staleness_history(np.array([[0], [0], [1], [0]], bool)).ravel().tolist(), [1, 2, 0, 1])

    def test_coverage_unreachable_and_no_selection(self):
        rounds = [{"t": t, "selected": [], "label_samples": [0, 0]} for t in range(4)]
        metrics = coverage_metrics(rounds, np.eye(2), np.zeros((4, 2), bool), np.array([1]))
        self.assertEqual(metrics["norm_presence"], [None, None])
        self.assertEqual(metrics["max_gap"], [4, 4])
        self.assertEqual(metrics["discovery_round"], {"1": 4})
        self.assertIsNone(metrics["max_client_share"])

    def test_final_worst_average_and_target(self):
        evaluations = [{"r": r, "per_class_acc": [r / 100, (65 - r) / 100]} for r in range(5, 65, 5)]
        result = model_metrics(evaluations, np.array([1]), target=.25)
        self.assertEqual(result["n_final_evals"], 10)
        self.assertEqual(result["rounds_to_target"], 25)
        self.assertAlmostEqual(result["worst_acc"], np.mean([min(row["per_class_acc"]) for row in evaluations[-10:]]))
        self.assertIsNone(model_metrics(evaluations, [], .9)["rounds_to_target"])
        self.assertIsNone(model_metrics([], [1])["mean_acc"])

    def test_periodic_pairing_and_early_filter(self):
        rounds = [{"t": t, "label_samples": [int(t % 20 < 10)]} for t in range(140)]
        evaluations = [{"r": r, "per_class_acc": [.8 if r % 20 == 10 else .5]} for r in range(5, 141, 5)]
        metrics = mechanism_metrics(rounds, evaluations, [0], True)
        self.assertEqual(metrics["n_cycles"], 2)
        self.assertAlmostEqual(metrics["forgetting_amplitude"], .3)


class InputAndIntegrationTests(unittest.TestCase):
    def test_corrupt_source_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "cifar10" / "cifar-10-batches-py"
            folder.mkdir(parents=True)
            (folder / "data_batch_1").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "CIFAR source MD5"):
                load_images("cifar10", temporary)

    def test_inputs_and_availability_checksums(self):
        expected = {"cifar10": ([14746, 14972, 14920], [20967, 20862, 20947]),
                    "fashion_mnist": ([15016, 14728, 14966], [21059, 20932, 21069])}
        for dataset, (random_sums, low_sums) in expected.items():
            self.assertEqual(len(validate_inputs(dataset)), 64)
            for seed in range(3):
                split = "rare_h05_seed%d" % seed
                _, arrays = load_split(dataset, split)
                self.assertEqual(load_availability(dataset, split, "random30").sum(), random_sums[seed])
                self.assertEqual(load_availability(dataset, split, "rare_low").sum(), low_sums[seed])
                reach = load_availability(dataset, split, "periodic").astype(int) @ (arrays["counts"] > 0).astype(int) > 0
                np.testing.assert_array_equal(reach[:, arrays["rare_classes"]].mean(axis=0), [.5, .5])
            with self.assertRaises(ValueError):
                load_availability(dataset, "iid_seed0", "rare_low")

    def test_core_count_and_no_duplicate_runs(self):
        core = list(grid_configs("core"))
        self.assertEqual(len(core), 480)
        self.assertEqual(len({str(run_folder("results", cfg)) for cfg in core}), 480)
        self.assertEqual(len(list(grid_configs("ablation"))), 24)
        self.assertEqual(len(list(grid_configs("full"))), 2448)

    def test_selection_logs_restart_and_deterministic_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = make_config("cifar10", "rare_h05_seed0", "always", 3, "ours", rounds=20, mode="selection")
            runner = ExperimentRunner(root, root / "unused")
            runner.run(cfg)
            folder = run_folder(root, cfg)
            self.assertTrue(is_complete(folder, cfg))
            self.assertEqual(runner.run(cfg, skip_completed=True), "skipped")
            with self.assertRaises(FileExistsError):
                runner.run(cfg)
            with self.assertRaises(FileExistsError):
                runner.run({**cfg, "rounds": 10}, restart_incomplete=True)
            generate_report(root)
            expected = [(root / name).read_bytes() for name in ("accuracy.csv", "coverage.csv", "SUMMARY.md")]
            generate_report(root)
            self.assertEqual(expected, [(root / name).read_bytes() for name in ("accuracy.csv", "coverage.csv", "SUMMARY.md")])
            (folder / "complete.json").unlink()
            runner.run(cfg, restart_incomplete=True)
            self.assertEqual(len(list((root / "failed").iterdir())), 1)

    def test_random_theoretical_rate_and_label_count(self):
        for dataset in ("cifar10", "fashion_mnist"):
            with self.subTest(dataset=dataset):
                self._check_random_theory(dataset)

    def _check_random_theory(self, dataset):
        for setting, h in (("rare_h20", 20), ("rare_h05", 5), ("rare_h02", 2), ("rare_c1_h10", 10)):
            for k in (3, 5):
                rates, labels = [], []
                expected_labels = []
                for seed in range(3):
                    _, arrays = load_split(dataset, setting + "_seed%d" % seed)
                    support = arrays["counts"] > 0
                    selector = selectors.Selector(100, 10, seed, k, "random")
                    selected = [selector.select(t, np.arange(100), k) for t in range(500)]
                    present = np.asarray([support[row].any(axis=0) for row in selected])
                    rates.extend(present[:, arrays["rare_classes"]].mean(axis=0))
                    labels.append(present.sum(axis=1).mean())
                    expected_labels.append(sum(1 - math.comb(100 - int(n), k) / math.comb(100, k)
                                               for n in support.sum(axis=0)))
                probability = 1 - math.comb(100 - h, k) / math.comb(100, k)
                self.assertLess(abs(np.mean(rates) - probability), .055)
                self.assertLess(abs(np.mean(labels) - np.mean(expected_labels)), .2)


class TrainingTests(unittest.TestCase):
    def test_batch_rng_and_cyclic_small_clients(self):
        from flsim.training import batch_indices
        first = batch_indices(np.arange(3), 0, 2, 1, 10, 50)
        self.assertEqual(first.shape, (10, 50))
        self.assertEqual(set(first.ravel()), {0, 1, 2})
        np.testing.assert_array_equal(first, batch_indices(np.arange(3), 0, 2, 1, 10, 50))
        self.assertFalse(np.array_equal(first, batch_indices(np.arange(3), 0, 3, 1, 10, 50)))

    def test_equal_average(self):
        import torch
        from flsim.training import equal_average
        result = equal_average([{"x": torch.tensor([2.])}, {"x": torch.tensor([10.])}])
        self.assertEqual(result["x"].item(), 6.)

    def test_pool_matches_adaptive_reference(self):
        import torch
        from flsim.training import DeterministicPool4
        for size in (7, 8):
            x = torch.randn(2, 3, size, size)
            torch.testing.assert_close(DeterministicPool4()(x), torch.nn.functional.adaptive_avg_pool2d(x, 4))

    def test_gpu_steps_aggregation_and_initialization(self):
        import torch
        from flsim.training import Trainer
        if not torch.cuda.is_available():
            self.skipTest("GPU test requires CUDA; run outside a GPU-restricted sandbox")
        for channels, size in ((1, 28), (3, 32)):
            x = np.random.RandomState(97).randint(0, 256, (20, channels, size, size), dtype=np.uint8)
            y = np.tile(np.arange(10), 2)
            cfg = make_config("cifar10", "rare_h05_seed0", "always", 3, "random", rounds=5, local_steps=2, batch_size=4)
            trainer = Trainer(x, y, x, y, cfg)
            initial = trainer.initial_state_hash
            clients = [np.arange(3), np.arange(3, 20)]
            # Derive two independent local results, then compare combined round to their equal mean.
            trainer.train_round(0, [0], clients)
            first = {key: value.clone() for key, value in trainer.model.state_dict().items()}
            trainer.reset(cfg)
            self.assertEqual(initial, trainer.initial_state_hash)
            trainer.train_round(0, [1], clients)
            second = {key: value.clone() for key, value in trainer.model.state_dict().items()}
            trainer.reset(cfg)
            trainer.train_round(0, [0, 1], clients)
            self.assertEqual(trainer.optimizer_steps, 4)
            for key, value in trainer.model.state_dict().items():
                torch.testing.assert_close(value, (first[key] + second[key]) / 2, rtol=0, atol=0)
            evaluation = trainer.evaluate()
            self.assertEqual(len(evaluation["per_class_acc"]), 10)
            trainer.reset({**cfg, "backend": "eager"})
            trainer.train_round(0, [0, 1], clients)
            for key, value in trainer.model.state_dict().items():
                torch.testing.assert_close(value, (first[key] + second[key]) / 2, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
