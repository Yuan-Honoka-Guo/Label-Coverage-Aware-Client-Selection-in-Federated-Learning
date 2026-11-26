"""Independent contract tests of the exported splits and public loaders."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import make_splits as cifar_splits

from .make_splits import BASE, load_availability, load_data, load_split


class SplitContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.labels = load_data()
        cls.paths = sorted((BASE / "splits").glob("*.npz"))
        cls.val = np.load(BASE / "splits" / "val_indices.npy", allow_pickle=False)

    def run_generator(self, *args):
        return subprocess.run([sys.executable, str(BASE / "make_splits.py"), *map(str, args)],
                              capture_output=True, text=True)

    def test_full_partition_and_histograms(self):
        self.assertEqual(len(self.paths), 27)
        self.assertEqual(len(self.val), 6000)
        self.assertEqual(self.images.shape, (60000, 28, 28))
        np.testing.assert_array_equal(np.bincount(self.labels[self.val]), [600] * 10)
        for path in self.paths:
            with self.subTest(split=path.name):
                clients, z = load_split(path)
                self.addCleanup(z.close)
                self.assertEqual(len(clients), 100)
                combined = np.concatenate(clients)
                self.assertEqual(len(combined), 54000)
                np.testing.assert_array_equal(np.sort(np.r_[combined, self.val]), np.arange(60000))
                np.testing.assert_array_equal(z["val_indices"], self.val)
                actual = np.array([np.bincount(self.labels[idx], minlength=10) for idx in clients])
                np.testing.assert_array_equal(actual, z["counts"])
                np.testing.assert_array_equal(actual.sum(axis=0), [5400] * 10)
                expected_rare = [[3, 7], [2, 9], [5, 7]][int(path.stem[-1])]
                if path.stem.startswith("rare_"):
                    np.testing.assert_array_equal(z["rare_classes"], expected_rare)
                    h = int(path.stem.split("_seed")[0].rsplit("h", 1)[1])
                    k = 1 if path.stem.startswith("rare_c1_") else 2
                    np.testing.assert_array_equal((actual > 0).sum(axis=1), [k] * 100)
                    np.testing.assert_array_equal((actual[:, expected_rare] > 0).sum(axis=0), [h, h])
                    np.testing.assert_array_equal((actual[:, expected_rare] > 0).any(axis=1),
                                                  z["rare_of_client"] >= 0)
                elif path.stem.startswith("iid"):
                    np.testing.assert_array_equal(actual, np.full((100, 10), 54))
                else:
                    self.assertGreaterEqual(int(actual.sum(axis=1).min()), 10)
        test_images, test_labels = load_data(train=False)
        self.assertEqual(test_images.shape, (10000, 28, 28))
        np.testing.assert_array_equal(np.bincount(test_labels), [1000] * 10)

    def test_availability_rules_and_shared_traces(self):
        self.assertEqual(len(list((BASE / "splits" / "avail").glob("*.npy"))), 24)
        for path in self.paths:
            _, z = load_split(path)
            self.addCleanup(z.close)
            seed = int(path.stem[-1])
            periodic = load_availability(path, "periodic")
            always = load_availability(path, "always")
            random30 = load_availability(path, "random30")
            np.testing.assert_array_equal(periodic[:10], np.tile(z["avail_group"] == 0, (10, 1)))
            np.testing.assert_array_equal(periodic[10:20], ~periodic[:10])
            np.testing.assert_array_equal(periodic, np.tile(periodic[:20], (25, 1)))
            self.assertEqual(int(periodic.sum()), 25000)
            self.assertTrue(always.all())
            shared = load_availability(BASE / "splits" / ("iid_seed%d.npz" % seed), "random30")
            np.testing.assert_array_equal(random30, shared)
            self.assertEqual(int(random30.sum()), [15016, 14728, 14966][seed])
            for avail in [periodic, always, random30]:
                self.assertEqual(avail.shape, (500, 100))
                self.assertEqual(avail.dtype, np.bool_)
                self.assertGreaterEqual(int(avail.sum(axis=1).min()), 5)
            if z["rare_classes"].size:
                rare_low = load_availability(path, "rare_low")
                reachable = periodic.astype(int) @ (z["counts"] > 0).astype(int) > 0
                np.testing.assert_array_equal(reachable[:, z["rare_classes"]].mean(axis=0), [.5, .5])
                # Equal thresholds must give equal events across settings; .15 events
                # must be a subset of .45 events under the shared base random draw.
                other_path = BASE / "splits" / ("rare_h20_seed%d.npz" % seed)
                _, other = load_split(other_path)
                self.addCleanup(other.close)
                other_trace = load_availability(other_path, "rare_low")
                rare_mask, other_mask = z["rare_of_client"] >= 0, other["rare_of_client"] >= 0
                equal = rare_mask == other_mask
                np.testing.assert_array_equal(rare_low[:, equal], other_trace[:, equal])
                lower = rare_mask & ~other_mask
                higher = ~rare_mask & other_mask
                self.assertTrue(np.all(~rare_low[:, lower] | other_trace[:, lower]))
                self.assertTrue(np.all(~other_trace[:, higher] | rare_low[:, higher]))
                self.assertGreaterEqual(int(rare_low.sum(axis=1).min()), 5)
            else:
                with self.assertRaises(ValueError):
                    load_availability(path, "rare_low")
        with self.assertRaises(ValueError):
            load_availability(self.paths[0], "unknown")

    def test_regeneration_and_corruption_detection(self):
        with tempfile.TemporaryDirectory(prefix="fashionmnist-verify-") as temp:
            out = Path(temp) / "splits"
            result = self.run_generator("--out-dir", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.run_generator("--out-dir", out, "--check-only")
            self.assertEqual(result.returncode, 0, result.stderr)
            # A one-index alteration must be caught even if the NPZ is readable.
            target = out / "rare_h05_seed0.npz"
            _, z = load_split(target)
            with z:
                z = {key: z[key] for key in z.files}
            z["indices"][0] = z["indices"][1]
            np.savez_compressed(target, **z)
            result = self.run_generator("--out-dir", out, "--check-only")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("On-disk mismatch", result.stderr)

    def test_reference_cannot_be_replaced_or_parameters_silently_changed(self):
        reference = BASE / "split_checksums.json"
        before = reference.read_bytes()
        with tempfile.TemporaryDirectory(prefix="fashionmnist-guards-") as temp:
            out = Path(temp) / "must-not-be-created"
            for args, message in [(["--init-reference"], "Reference exists"),
                                  (["--val-per-class", "500"], "differs from FashionMNIST reference")]:
                result = self.run_generator("--out-dir", out, *args)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(out.exists())
        self.assertEqual(reference.read_bytes(), before)

    def test_existing_repository_loaders_read_fashionmnist(self):
        for path in self.paths:
            expected_clients, expected = load_split(path)
            actual_clients, actual = cifar_splits.load_split(str(path))
            with expected, actual:
                self.assertIsInstance(expected, np.lib.npyio.NpzFile)
                self.assertEqual(set(actual.files), set(expected.files))
                for key in actual.files:
                    np.testing.assert_array_equal(actual[key], expected[key])
                for actual_idx, expected_idx in zip(actual_clients, expected_clients):
                    np.testing.assert_array_equal(actual_idx, expected_idx)
                modes = ["always", "random30", "periodic"]
                if expected["rare_classes"].size:
                    modes.append("rare_low")
                for mode in modes:
                    np.testing.assert_array_equal(
                        cifar_splits.load_availability(str(path), mode),
                        load_availability(path, mode))
        # The FashionMNIST loader also accepts the existing CIFAR-10 artifacts.
        path = BASE.parent / "splits" / "rare_h05_seed0.npz"
        clients, z = load_split(path)
        with z:
            self.assertEqual(sum(map(len, clients)), 45000)
        for mode in ["always", "random30", "periodic", "rare_low"]:
            np.testing.assert_array_equal(load_availability(path, mode),
                                          cifar_splits.load_availability(str(path), mode))


if __name__ == "__main__":
    unittest.main(verbosity=2)
