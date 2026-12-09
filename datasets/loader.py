from torch.utils.data import DataLoader

from datasets.build import build_dataset


def construct_loader(cfg, split):
    section = getattr(cfg, split.upper())
    return DataLoader(
        build_dataset(cfg, split),
        batch_size=section.BATCH_SIZE,
        shuffle=section.SHUFFLE,
        num_workers=cfg.DATA_LOADER.NUM_WORKERS,
        pin_memory=cfg.DATA_LOADER.PIN_MEMORY,
        drop_last=section.DROP_LAST,
    )


def get_train_dataloader(cfg):
    return construct_loader(cfg, "train")


def get_val_dataloader(cfg):
    return construct_loader(cfg, "val")


def get_test_dataloader(cfg):
    return construct_loader(cfg, "test")
