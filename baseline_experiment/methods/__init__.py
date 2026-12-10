"""Six baseline selectors; other team methods are intentionally out of scope."""
from .base import Selector
from .random import RandomSelector
from .rbcs_f import RBCSFSelector
from .coverage_greedy import CoverageGreedySelector

from .size_prop import SizePropSelector
from .fed_cbs import FedCBSSelector
from .rpow_d import RPowerOfChoiceSelector

METHODS = {'random': RandomSelector, 'rbcs_f': RBCSFSelector,
           'coverage_greedy': CoverageGreedySelector, 'size_prop': SizePropSelector,
           'fed_cbs': FedCBSSelector, 'rpow_d': RPowerOfChoiceSelector}


def make_selector(method, n_clients=100, n_classes=10, seed=0, **kwargs):
    if method not in METHODS:
        raise ValueError(f'Unknown baseline: {method}; choose from {tuple(METHODS)}')
    return METHODS[method](n_clients=n_clients, n_classes=n_classes, seed=seed, **kwargs)
