import os

import torch

from models import DLinear, FreTS, MICN, OLS, PatchTST, iTransformer


MODELS = {
    "iTransformer": iTransformer,
    "PatchTST": PatchTST,
    "DLinear": DLinear,
    "OLS": OLS,
    "FreTS": FreTS,
    "MICN": MICN,
}


def build_model(cfg):
    if cfg.MODEL.NAME not in MODELS:
        raise ValueError(f"unsupported Table 1 model: {cfg.MODEL.NAME}")
    model = MODELS[cfg.MODEL.NAME].Model(cfg.MODEL)
    return model.to("cuda" if torch.cuda.is_available() else "cpu")


def load_best_model(cfg, model):
    model_path = os.path.join(cfg.TRAIN.CHECKPOINT_DIR, "checkpoint_best.pth")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"checkpoint not found: {model_path}")
    print(f"Loading checkpoint from {model_path}")
    checkpoint = torch.load(model_path, map_location="cpu")
    state_dict = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    return model
