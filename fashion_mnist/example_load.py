"""Run with a Python environment containing NumPy. No dataset downloads."""
import numpy as np

from .make_splits import BASE, load_availability, load_data, load_split


def main():
    images, labels = load_data()
    test_images, test_labels = load_data(train=False)
    split_path = BASE / "splits" / "rare_h05_seed0.npz"
    clients, split = load_split(split_path)
    with split:
        histogram = split["counts"][0]
        val_indices = split["val_indices"]
    availability = load_availability(split_path, "rare_low")

    # Pick client 0 and prepare one example batch for a CNN (N,C,H,W).
    # A training loop should sample/shuffle batches using its own sim_seed.
    indices = clients[0][:50]
    x = images[indices, None, :, :].astype(np.float32) / 255.0
    y = labels[indices].astype(np.int64)
    print("Train source:", images.shape, labels.shape)
    print("Client 0:", len(clients[0]), "samples; histogram:", histogram)
    print("Example batch:", x.shape, x.dtype, y.shape, y.dtype)
    print("Validation:", len(val_indices))
    print("Test:", test_images.shape, test_labels.shape)
    print("Availability:", availability.shape, availability.dtype)
    print("Round 0 candidates:", np.flatnonzero(availability[0]).tolist())


if __name__ == "__main__":
    main()
