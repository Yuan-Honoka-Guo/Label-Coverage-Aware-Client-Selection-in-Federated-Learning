**Label-Coverage-Aware Client Selection in Federated Learning**


*Research Question*
In federated learning, only a subset of clients can participate in each training round. Under non-IID data, this partial participation may cause some labels—especially rare labels—to be repeatedly missing from training.


We ask: Can client selection explicitly account for label coverage across training rounds to prevent label starvation and improve rare-class and worst-class performance? More specifically, we study whether prioritizing clients that contain labels that have been underrepresented or missing in recent rounds can outperform random sampling and class-balance-based client selection under the same participation budget.


*Key contributions*:


LCD-aware client selection: Move beyond the traditional focus on Label Distribution Skew (LDS) by explicitly considering label coverage deficiency during client selection.
History-aware label coverage: Maintain an observation window over recent training rounds to track label exposure and prioritize clients containing labels that have been repeatedly underrepresented or missing.

*Related Work*


Fed-CBS: A Heterogeneity-Aware Client Sampling Mechanism for Federated Learning via Class-Imbalance Reduction (ICML2023)
Heterogeneity-Guided Client Sampling: Towards Fast and Efficient Non-IID Federated Learning (Neurips 2024)
Disentangling Federated Learning Heterogeneity: A Dual-Perspective Analysis of Quantifying Skew Versus Scarcity (AISTATS 2026)


*Teamwork*


[Yuan Guo]: CIFAR-10 & Experiment Design
[Dee He]: FashionMNIST & Experiment Design
[Zhexiang Li]: Literature Review
[Chenglong]: Baseline Paper Reproduction
[Yuyang]: Method & Main Experiment

## FashionMNIST data and client splits

`fashion_mnist/` adds 27 fixed FashionMNIST splits (9 settings × seeds 0, 1, 2),
24 availability files, and an independent content-hash reference. Original images
are downloaded separately; the committed splits contain indices, not image copies.
The CIFAR-10 data, generator, splits, and reference remain under the existing root paths.

| Dataset subset | Images | Images per class |
| --- | ---: | ---: |
| Client training pool | 54,000 | 5,400 |
| Shared validation set | 6,000 | 600 |
| Original test set | 10,000 | 1,000 |

The validation set is a stratified 10% holdout of the official 60,000-image training
set, shared across all 27 configurations. Indices refer to the official training
IDX order (`0..59999`). Images are 28×28 grayscale; no JPG/PNG conversion is needed.

### Setup and verification

Run these commands from the repository root in a Python >=3.8 environment with NumPy:

```bash
python -m pip install numpy
python -m fashion_mnist.download_data
python -m fashion_mnist.make_splits --check-only
python -m fashion_mnist.example_load
python -m unittest fashion_mnist.test_splits -v
```

The downloader retrieves the four official gzip files into the ignored
`fashion_mnist/raw/` directory and checks their official MD5 hashes. The loader
reads gzip files directly, or the corresponding extracted IDX files if present.
`--check-only` verifies the data, regenerates the expected splits in memory, and
checks the committed arrays, metadata, and summary without modifying them.
Data download is only needed for training and source-data validation; the committed
split and availability files can be read without downloading images.

To use an existing dataset directory or regenerate files:

```bash
python -m fashion_mnist.make_splits --data-dir /path/to/FashionMNIST --check-only
python -m fashion_mnist.make_splits
```

The existing reference is checked **before** regeneration writes any files.
Do not edit `fashion_mnist/split_checksums.json` by hand. `--init-reference` is
only for creating a separate new reference and refuses to replace an existing one.
To experiment with a different validation size, use separate `--out-dir` and
`--reference` paths as well as `--init-reference`; the committed default is 600 per class.

### Same loading interface for both datasets

The existing root loaders work with either dataset; only the split path changes:

```python
from make_splits import load_split, load_availability
from fashion_mnist.make_splits import load_data

path = "fashion_mnist/splits/rare_h05_seed0.npz"
clients, z = load_split(path)  # list of index arrays, open numpy NpzFile
with z:
    counts = z["counts"]
    val_indices = z["val_indices"]
avail = load_availability(path, "rare_low")  # (500, 100), bool

images, labels = load_data()  # uint8: (60000, 28, 28), (60000,)
test_images, test_labels = load_data(train=False)
client_0_images = images[clients[0]]
client_0_labels = labels[clients[0]]
validation_images = images[val_indices]
validation_labels = labels[val_indices]
```

`fashion_mnist.make_splits` also exposes the same `load_split(path)` and
`load_availability(path, mode)` signatures and return types. NPZ keys match the
CIFAR-10 schema: `indices`, `ptr`, `counts`, `rare_classes`, `rare_of_client`,
`val_indices`, `avail_periodic`, `avail_group`. The sample counts and index bounds
are dataset-specific. Close the returned `NpzFile` after reading it.

### Configurations and reproducibility

- Two classes per client: `rare_h20`, `rare_h10`, `rare_h05`, `rare_h02`.
- One class per client: `rare_c1_h10`, `rare_c1_h05`, `rare_c1_h02`.
- Auxiliary configurations: `iid`, `dir_a0.1`.
- Availability: `always`, `random30`, `periodic`, `rare_low`; 500 rounds each.
  `rare_low` is undefined for IID and Dirichlet and raises `ValueError`.

Each rare class has exactly `h` holders, and a client holds at most one rare class.
Common-class holder counts differ by at most one. Each class's 5,400 samples are
split evenly among its holders, with remainder differences of at most one sample.
Rare-class IDs remain `[3,7]`, `[2,9]`, `[5,7]` for seeds 0, 1, 2 respectively;
their FashionMNIST names are in `fashion_mnist/splits/meta.json`.

This is an independent FashionMNIST implementation with a compatible file and
loader contract, not identical random draws to the CIFAR-10 generator. In particular:

- FashionMNIST IID is exactly class-balanced: 540 samples/client, 54/class.
  The CIFAR-10 implementation shuffles the pool and divides it equally, allowing
  within-client class-count fluctuations.
- Rare-holder construction, Dirichlet random draw order, and random seed streams
  are independent. All random draws use NumPy `RandomState`; seed definitions are
  recorded in metadata. Dirichlet uses alpha 0.1 and retries until each client has
  at least 10 samples.
- Online probabilities and periodic rules match `HANDOFF.md`, but actual client
  identities and traces differ. Use the FashionMNIST reference and summary for
  this dataset instead of the CIFAR-10 numerical self-check table.

| Seed | `random30.sum()` | `rare_low.sum()` for `rare_h05` | `periodic.sum()` | `always.sum()` |
| --- | ---: | ---: | ---: | ---: |
| 0 | 15016 | 21059 | 25000 | 50000 |
| 1 | 14728 | 20932 | 25000 | 50000 |
| 2 | 14966 | 21069 | 25000 | 50000 |

All methods within a FashionMNIST configuration must use the same split and trace.
As specified in `HANDOFF.md`, train with fixed local steps and equal client weights;
histograms become visible to non-oracle selectors only after client participation.
The provided `counts` and rare-class metadata are for data setup and evaluation,
not advance information for those selectors. Use validation data for tuning and
the original test set for evaluation. This addition prepares data only; it does
not implement the federated simulator or claim training results.

Tests cover sample coverage and train/validation isolation, class and holder counts,
availability rules, compatibility with the root loaders, deterministic regeneration,
corruption detection, and reference-overwrite protection. Cross-machine/version
reproducibility has not yet been independently tested for FashionMNIST.
