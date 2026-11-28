"""Fixed-step, equal-weight federated training. CUDA is mandatory."""
import copy
import hashlib
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn


class DeterministicPool4(nn.Module):
    """Adaptive 4x4 averaging expressed as deterministic separable matmuls.

    PyTorch's CUDA adaptive-average-pool backward is nondeterministic. These
    fixed averaging matrices implement the same bins for 7x7 and 8x8 inputs.
    """
    def __init__(self):
        super().__init__()
        for size in (7, 8):
            weights = torch.zeros(4, size)
            for i in range(4):
                start, end = math.floor(i * size / 4), math.ceil((i + 1) * size / 4)
                weights[i, start:end] = 1 / (end - start)
            self.register_buffer("weights%d" % size, weights, persistent=False)

    def forward(self, x):
        weights = getattr(self, "weights%d" % x.shape[-1])
        return torch.matmul(torch.matmul(weights, x), weights.t())


class SmallCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), DeterministicPool4(),
            nn.Flatten(), nn.Linear(2048, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


def setup_cuda(seed):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Check nvidia-smi and GPU access; CPU fallback is disabled.")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def batch_indices(client_indices, seed, t, client, steps, batch_size):
    rng = np.random.RandomState([seed, 202, t, int(client)])
    pieces, remaining = [], steps * batch_size
    while remaining:
        permutation = rng.permutation(client_indices)
        piece = permutation[:remaining]
        if not len(piece):
            raise ValueError("Empty client")
        pieces.append(piece)
        remaining -= len(piece)
    return np.concatenate(pieces).reshape(steps, batch_size)


def state_hash(model):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def equal_average(states):
    if not states:
        raise ValueError("Cannot average empty states")
    return {key: torch.stack([state[key] for state in states]).mean(dim=0)
            for key in states[0]}


class Trainer:
    def __init__(self, images, labels, test_images, test_labels, config):
        setup_cuda(config["sim_seed"])
        self.config = config
        self.device = torch.device("cuda:0")
        # Both datasets comfortably fit on a 24 GB GPU; transfer once per dataset.
        self.x = torch.as_tensor(images, device=self.device).float().div_(255)
        self.y = torch.as_tensor(labels, device=self.device)
        self.tx = torch.as_tensor(test_images, device=self.device).float().div_(255)
        self.ty = torch.as_tensor(test_labels, device=self.device)
        self.model = SmallCNN(images.shape[1]).to(self.device)
        self.local = copy.deepcopy(self.model)
        self.initial_state_hash = state_hash(self.model)
        self.optimizer_steps = 0
        self.graph = None
        self.graph_signature = None

    def reset(self, config):
        self.config = config
        setup_cuda(config["sim_seed"])
        self.model.load_state_dict(SmallCNN(self.x.shape[1]).state_dict())
        self.initial_state_hash = state_hash(self.model)
        self.optimizer_steps = 0

    def _capture_local(self, indices):
        signature = (self.config["local_steps"], self.config["batch_size"], self.config["lr"])
        if self.graph is not None and self.graph_signature == signature:
            return
        self.graph = None
        self.graph_indices = indices.clone()
        optimizer = torch.optim.SGD(self.local.parameters(), lr=self.config["lr"],
                                    momentum=0, weight_decay=0, foreach=False)

        def block():
            for batch in self.graph_indices:
                optimizer.zero_grad(set_to_none=False)
                loss = nn.functional.cross_entropy(self.local(self.x[batch]), self.y[batch])
                loss.backward()
                optimizer.step()

        # Warmup/capture affect only scratch local weights, which are restored
        # from the global model before every real client update.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.local.load_state_dict(self.model.state_dict())
                block()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            block()
        self.graph_signature = signature

    def train_round(self, t, selected, clients):
        if not len(selected):
            return
        global_state = self.model.state_dict()
        aggregate = {key: torch.zeros_like(value) for key, value in global_state.items()}
        self.local.train()
        for client in selected:
            self.local.load_state_dict(global_state)
            optimizer = torch.optim.SGD(self.local.parameters(), lr=self.config["lr"],
                                        momentum=0, weight_decay=0, foreach=False)
            indices = batch_indices(clients[client], self.config["sim_seed"], t, client,
                                    self.config["local_steps"], self.config["batch_size"])
            indices = torch.as_tensor(indices, device=self.device)
            if self.config["backend"] == "cuda_graph":
                self._capture_local(indices)
                self.local.load_state_dict(global_state)
                self.graph_indices.copy_(indices)
                self.graph.replay()
                self.optimizer_steps += self.config["local_steps"]
            else:
                for batch in indices:
                    optimizer.zero_grad(set_to_none=True)
                    loss = nn.functional.cross_entropy(self.local(self.x[batch]), self.y[batch])
                    loss.backward()
                    optimizer.step()
                    self.optimizer_steps += 1
            with torch.no_grad():
                for key, value in self.local.state_dict().items():
                    aggregate[key].add_(value)
        with torch.no_grad():
            for value in aggregate.values():
                value.div_(len(selected))
            self.model.load_state_dict(aggregate)

    @torch.inference_mode()
    def evaluate(self):
        self.model.eval()
        parameters = torch.cat([value.detach().reshape(-1) for value in self.model.parameters()])
        if not torch.isfinite(parameters).all().item():
            raise FloatingPointError("Non-finite global model parameters")
        correct = torch.zeros(10, dtype=torch.int64, device=self.device)
        total = torch.bincount(self.ty, minlength=10)
        for start in range(0, len(self.ty), self.config["eval_batch_size"]):
            labels = self.ty[start:start + self.config["eval_batch_size"]]
            predictions = self.model(self.tx[start:start + len(labels)]).argmax(dim=1)
            correct += torch.bincount(labels[predictions == labels], minlength=10)
        accuracies = (correct.double() / total).cpu().tolist()
        return {"per_class_acc": accuracies, "mean_acc": float(np.mean(accuracies))}

    def save(self, path):
        torch.save({"state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "config": self.config, "optimizer_steps": self.optimizer_steps}, path)
