"""Optional standalone PyTorch simulator using the team's fixed-step equal-weight protocol."""

import copy
import pickle

import numpy as np
import torch
from torch import nn


def load_images(dataset, root, clients, counts, val, eval_set):
    if dataset == "cifar10":
        folder = root / "cifar-10-batches-py"

        def read(name):
            # Official CIFAR-10 Python batch files only (pickle is not safe for untrusted inputs).
            with (folder / name).open("rb") as f:
                d = pickle.load(f, encoding="bytes")
            return np.asarray(d[b"data"], dtype=np.uint8).reshape(
                -1, 3, 32, 32
            ), np.asarray(d[b"labels"], dtype=np.int64)

        batches = [read(f"data_batch_{i}") for i in range(1, 6)]
        x = np.concatenate([b[0] for b in batches])
        y = np.concatenate([b[1] for b in batches])
        tx, ty = read("test_batch")
    else:
        from fashion_mnist.make_splits import load_data

        x, y = load_data()
        tx, ty = load_data(train=False)
        x = x[:, None, :, :]
        tx = tx[:, None, :, :]
    if eval_set == "val":
        tx, ty = x[val], y[val]
    # Check actual dataset order against every client histogram and train/val partition.
    flat = np.concatenate(clients)
    if not np.array_equal(np.sort(np.r_[flat, val]), np.arange(len(y))):
        raise ValueError("Client/validation indices do not partition training data")
    if not np.array_equal(
        np.stack([np.bincount(y[idx], minlength=10) for idx in clients]), counts
    ):
        raise ValueError("Raw labels do not match fixed client histograms")
    return tuple(
        torch.from_numpy(np.array(a, dtype=d, copy=True))
        for a, d in [(x, np.uint8), (y, np.int64), (tx, np.uint8), (ty, np.int64)]
    )


class CNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def batch_stream(indices, batch_size, steps, rng):
    # Shuffle each pass; cycle across epochs if needed. Always exactly steps*batch_size samples.
    needed = batch_size * steps
    buf = np.concatenate(
        [
            rng.permutation(indices)
            for _ in range((needed + len(indices) - 1) // len(indices))
        ]
    )[:needed]
    return buf.reshape(steps, batch_size)


class Trainer:
    def __init__(self, data, clients, args):
        self.args = args
        self.clients = clients
        device = (
            "cuda"
            if args.device == "auto" and torch.cuda.is_available()
            else "cpu"
            if args.device == "auto"
            else args.device
        )
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA not available: check PyTorch installation and driver"
            )
        self.device = torch.device(device)
        torch.manual_seed(args.seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        # Keep source images uint8; GPU transfers occur per batch. No Windows workers.
        self.x, self.y, self.tx, self.ty = data
        self.global_model = CNN(self.x.shape[1]).to(self.device)
        self.local_model = copy.deepcopy(self.global_model)
        self.loss = nn.CrossEntropyLoss()

    def round(self, t, selected):
        if not len(selected):
            return np.zeros(10, dtype=np.int64), {}
        exposure = np.zeros(10, dtype=np.int64)
        losses = {}
        initial = self.global_model.state_dict()
        acc = {k: torch.zeros_like(v) for k, v in initial.items()}
        # Canonical order for floating point accumulation, independent of selector order.
        for cid in sorted(map(int, selected)):
            self.local_model.load_state_dict(initial)
            self.local_model.train()
            opt = torch.optim.SGD(self.local_model.parameters(), lr=self.args.lr)
            rng = np.random.RandomState([self.args.seed, t, cid, 77])
            loss_sum = torch.zeros((), device=self.device)
            for idx in batch_stream(
                self.clients[cid], self.args.batch_size, self.args.local_steps, rng
            ):
                exposure += np.bincount(self.y[idx].numpy(), minlength=10)
                xb = self.x[idx].to(self.device, dtype=torch.float32) / 255.0
                yb = self.y[idx].to(self.device)
                opt.zero_grad(set_to_none=True)
                loss = self.loss(self.local_model(xb), yb)
                loss.backward()
                opt.step()
                loss_sum += loss.detach()
            losses[cid] = float(loss_sum.item() / self.args.local_steps)
            for k, v in self.local_model.state_dict().items():
                acc[k].add_(v)
        self.global_model.load_state_dict(
            {k: v / len(selected) for k, v in acc.items()}
        )
        return exposure, losses

    @torch.no_grad()
    def evaluate(self):
        self.global_model.eval()
        correct = np.zeros(10, dtype=np.int64)
        total = np.zeros(10, dtype=np.int64)
        for i in range(0, len(self.ty), 256):
            y = self.ty[i : i + 256].numpy()
            pred = (
                self.global_model(
                    self.tx[i : i + 256].to(self.device, dtype=torch.float32) / 255.0
                )
                .argmax(1)
                .cpu()
                .numpy()
            )
            total += np.bincount(y, minlength=10)
            correct += np.bincount(y[y == pred], minlength=10)
        if not (total > 0).all():
            raise ValueError("Evaluation set must contain all ten classes")
        return correct / total
