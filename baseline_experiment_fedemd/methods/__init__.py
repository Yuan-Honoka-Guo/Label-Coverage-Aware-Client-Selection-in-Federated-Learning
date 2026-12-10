"""Eight baseline selectors; target grid uses six non-overlapping methods."""
from .base import Selector
from .random import RandomSelector
from .rbcs_f import RBCSFSelector
from .coverage_greedy import CoverageGreedySelector

from .size_prop import SizePropSelector
from .fed_cbs import FedCBSSelector
from .rpow_d import RPowerOfChoiceSelector

from .fed_emd import FedEMDSelector
from .fed_budget import FedBudgetSelector

METHODS = {'random': RandomSelector, 'rbcs_f': RBCSFSelector,
           'coverage_greedy': CoverageGreedySelector, 'size_prop': SizePropSelector,
           'fed_cbs': FedCBSSelector, 'rpow_d': RPowerOfChoiceSelector, 'fed_emd': FedEMDSelector, 'fed_budget': FedBudgetSelector}


def make_selector(method, n_clients=100, n_classes=10, seed=0, **kwargs):
    if method not in METHODS:
        raise ValueError(f'Unknown baseline: {method}; choose from {tuple(METHODS)}')
    return METHODS[method](n_clients=n_clients, n_classes=n_classes, seed=seed, **kwargs)
