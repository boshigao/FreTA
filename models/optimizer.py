import torch

import utils.lr_policy as lr_policy


def get_optimizer(parameters, cfg):
    if cfg.SOLVER.OPTIMIZING_METHOD != "adam":
        raise ValueError("only Adam is used by the released Table 1 pipeline")
    return torch.optim.Adam(
        parameters,
        lr=cfg.SOLVER.BASE_LR,
        weight_decay=cfg.SOLVER.WEIGHT_DECAY,
    )


def construct_optimizer(model, cfg):
    return get_optimizer([parameter for parameter in model.parameters() if parameter.requires_grad], cfg)


def get_epoch_lr(cur_epoch, cfg):
    return lr_policy.get_lr_at_epoch(cfg, cur_epoch)


def set_lr(optimizer, new_lr):
    for group in optimizer.param_groups:
        group["lr"] = new_lr
