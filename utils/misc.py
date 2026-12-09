import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mkdir(directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_inputs(inputs):
    if isinstance(inputs, torch.Tensor):
        return inputs.float().to("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(inputs, (tuple, list)):
        return type(inputs)(prepare_inputs(value) for value in inputs)
    return inputs


def require_absolute_path(path, name):
    if not os.path.isabs(path):
        raise ValueError(f"{name} must be an absolute path: {path}")
