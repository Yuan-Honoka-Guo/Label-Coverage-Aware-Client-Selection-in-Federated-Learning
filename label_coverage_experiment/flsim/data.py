"""Standalone, immutable experiment inputs and official image preparation."""
import gzip
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import pickle
from pathlib import Path
import shutil
import struct
import tarfile
from urllib.request import Request, urlopen

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent / "datasets"
DATASETS = ("cifar10", "fashion_mnist")
FASHION_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
# Official torchvision CIFAR-10 integrity constants (v0.21.0).
CIFAR_MD5 = {
    "data_batch_1": "c99cafc152244af753f735de768cd75f",
    "data_batch_2": "d4bba439e000b95fd0a9bffe97cbabec",
    "data_batch_3": "54ebc095f3ab1f0389bbae665268c751",
    "data_batch_4": "634d18415352ddfa80567beed471001a",
    "data_batch_5": "482c414d41f54cd18b22e5b47cb7c3cb",
    "test_batch": "40351d587109b95175f43aff81a1287e",
}
HASHED_KEYS = ("indices", "ptr", "counts", "val_indices", "rare_classes",
               "rare_of_client", "avail_periodic", "avail_group")


def fashion_hash(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.asarray(arrays[key])
        a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
        header = json.dumps([key, a.dtype.str, list(a.shape)], separators=(",", ":"))
        h.update(header.encode("ascii") + b"\0")
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def cifar_hash(arrays):
    h = hashlib.sha256()
    for key in HASHED_KEYS:
        if key in arrays:
            a = np.ascontiguousarray(np.asarray(arrays[key]).astype("<i8"))
            h.update(key.encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


def cifar_array_hash(array):
    a = np.ascontiguousarray(np.asarray(array).astype("<i8"))
    return hashlib.sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def validate_inputs(dataset):
    folder = ROOT / "inputs" / dataset
    reference = json.loads((folder / "reference.json").read_text())
    if dataset == "cifar10":
        for name, expected in reference.items():
            if name.startswith("_"):
                continue
            suffix = ".npy" if name.startswith("avail/") else ".npz"
            path = folder / (name + suffix)
            if suffix == ".npz":
                with np.load(path, allow_pickle=False) as z:
                    actual = cifar_hash(z)
            else:
                actual = cifar_array_hash(np.load(path, allow_pickle=False))
            if actual != expected:
                raise ValueError("Input checksum mismatch: " + str(path))
    else:
        for name, expected in reference["artifacts"].items():
            path = folder / name
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as z:
                    actual = fashion_hash(z)
            else:
                actual = fashion_hash({"array": np.load(path, allow_pickle=False)})
            if actual != expected:
                raise ValueError("Input checksum mismatch: " + str(path))
        if fashion_hash({"array": np.ones((500, 100), dtype=bool)}) != reference["always_sha256"]:
            raise ValueError("Always trace checksum mismatch")
    return hashlib.sha256((folder / "reference.json").read_bytes()).hexdigest()


def load_split(dataset, split):
    with np.load(ROOT / "inputs" / dataset / (split + ".npz"), allow_pickle=False) as z:
        arrays = {key: z[key].copy() for key in z.files}
    clients = [arrays["indices"][a:b] for a, b in zip(arrays["ptr"][:-1], arrays["ptr"][1:])]
    return clients, arrays


def load_availability(dataset, split, mode):
    folder = ROOT / "inputs" / dataset
    with np.load(folder / (split + ".npz"), allow_pickle=False) as z:
        if mode == "always":
            return np.ones_like(z["avail_periodic"], dtype=bool)
        if mode == "periodic":
            return z["avail_periodic"].copy()
        if mode == "rare_low" and not len(z["rare_classes"]):
            raise ValueError("rare_low is undefined for IID/Dirichlet")
    if mode == "random30":
        filename = "random30_seed" + split.rsplit("_seed", 1)[1] + ".npy"
    elif mode == "rare_low":
        filename = "rare_low_" + split + ".npy"
    else:
        raise ValueError("Unknown availability mode: " + mode)
    array = np.load(folder / "avail" / filename, allow_pickle=False)
    if array.shape != (500, 100) or array.dtype != np.bool_:
        raise ValueError("Invalid availability trace")
    return array


def _download(url, destination, md5):
    destination = Path(destination)
    if destination.exists() and hashlib.md5(destination.read_bytes()).hexdigest() == md5:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urlopen(Request(url, method="HEAD"), timeout=60) as response:
        length = int(response.headers.get("Content-Length", "0"))
        ranged = response.headers.get("Accept-Ranges") == "bytes" and length > 64 * 1024**2
    if ranged:
        parts = destination.parent / (destination.name + ".parts")
        parts.mkdir(exist_ok=True)

        def fetch(index):
            start, stop = index * length // 8, (index + 1) * length // 8
            part = parts / ("%02d" % index)
            if part.exists() and part.stat().st_size == stop - start:
                return part
            request = Request(url, headers={"Range": f"bytes={start}-{stop - 1}"})
            with urlopen(request, timeout=60) as response:
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop - 1}/{length}":
                    raise ValueError("Server did not honor download range")
                with part.open("wb") as output:
                    shutil.copyfileobj(response, output)
            if part.stat().st_size != stop - start:
                raise ValueError("Incomplete download range")
            return part

        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = list(pool.map(fetch, range(8)))
        with temporary.open("wb") as output:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, output)
    else:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
    if hashlib.md5(temporary.read_bytes()).hexdigest() != md5:
        raise ValueError("Official source MD5 mismatch: " + str(destination))
    temporary.replace(destination)


def prepare_data(data_root, datasets=DATASETS):
    data_root = Path(data_root)
    for dataset in datasets:
        if dataset == "fashion_mnist":
            source = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
            for name, md5 in FASHION_MD5.items():
                _download(source + name, data_root / dataset / name, md5)
        else:
            archive = data_root / dataset / "cifar-10-python.tar.gz"
            _download("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz", archive,
                      "c58f30108f718f92721af3b95e74349a")
            destination = archive.parent.resolve()
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    target = (destination / member.name).resolve()
                    if not target.is_relative_to(destination) or not (member.isfile() or member.isdir()):
                        raise ValueError("Unsafe CIFAR archive member")
                tar.extractall(destination)
        load_images(dataset, data_root)
        print("Verified official images:", dataset, flush=True)


def _read_idx(folder, name, shape):
    packed = folder / (name + ".gz")
    if hashlib.md5(packed.read_bytes()).hexdigest() != FASHION_MD5[packed.name]:
        raise ValueError("FashionMNIST source MD5 mismatch")
    raw = gzip.decompress(packed.read_bytes())
    ndim = len(shape)
    if struct.unpack(">I", raw[:4])[0] != 0x800 + ndim:
        raise ValueError("IDX magic mismatch")
    if struct.unpack(">" + "I" * ndim, raw[4:4 + 4 * ndim]) != shape:
        raise ValueError("IDX shape mismatch")
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(shape).copy()


def load_images(dataset, data_root):
    folder = Path(data_root) / dataset
    if dataset == "fashion_mnist":
        x = _read_idx(folder, "train-images-idx3-ubyte", (60000, 28, 28))[:, None]
        y = _read_idx(folder, "train-labels-idx1-ubyte", (60000,))
        tx = _read_idx(folder, "t10k-images-idx3-ubyte", (10000, 28, 28))[:, None]
        ty = _read_idx(folder, "t10k-labels-idx1-ubyte", (10000,))
        reference = json.loads((ROOT / "inputs" / dataset / "reference.json").read_text())
        for labels, key in [(y, "train_labels_sha256"), (ty, "test_labels_sha256")]:
            if fashion_hash({"labels": labels}) != reference["metadata"][key]:
                raise ValueError("FashionMNIST label order mismatch")
    else:
        batch_folder = folder / "cifar-10-batches-py"
        images, labels = [], []
        for name in ["data_batch_%d" % i for i in range(1, 6)] + ["test_batch"]:
            if hashlib.md5((batch_folder / name).read_bytes()).hexdigest() != CIFAR_MD5[name]:
                raise ValueError("CIFAR source MD5 mismatch: " + name)
            with (batch_folder / name).open("rb") as source:
                batch = pickle.load(source, encoding="bytes")
            images.append(batch[b"data"].reshape(-1, 3, 32, 32))
            labels.append(np.asarray(batch[b"labels"], dtype=np.int64))
        x, y = np.concatenate(images[:5]), np.concatenate(labels[:5])
        tx, ty = images[5], labels[5]
        reference = json.loads((ROOT / "inputs" / dataset / "reference.json").read_text())
        if hashlib.sha256(y.astype("<i8").tobytes()).hexdigest() != reference["_train_labels"]:
            raise ValueError("CIFAR label order mismatch")
    return x, y.astype(np.int64), tx, ty.astype(np.int64)


def verify_partition(clients, arrays, labels):
    combined = np.concatenate(clients)
    if not np.array_equal(np.sort(np.r_[combined, arrays["val_indices"]]), np.arange(len(labels))):
        raise ValueError("Train/validation partition mismatch")
    counts = np.asarray([np.bincount(labels[idx], minlength=10) for idx in clients])
    if not np.array_equal(counts, arrays["counts"]):
        raise ValueError("Client labels do not match fixed histograms")
