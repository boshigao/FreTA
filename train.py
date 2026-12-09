import os

from datasets.build import update_cfg_from_dataset
from models.build import build_model
from trainer import build_trainer
from utils.misc import require_absolute_path, set_seeds
from utils.parser import load_config, parse_args


def main():
    cfg = load_config(parse_args())
    require_absolute_path(cfg.DATA.BASE_DIR, "DATA.BASE_DIR")
    require_absolute_path(cfg.TRAIN.CHECKPOINT_DIR, "TRAIN.CHECKPOINT_DIR")
    update_cfg_from_dataset(cfg, cfg.DATA.NAME)
    os.makedirs(cfg.TRAIN.CHECKPOINT_DIR, exist_ok=True)
    set_seeds(cfg.SEED)
    build_trainer(cfg, build_model(cfg)).train()


if __name__ == "__main__":
    main()
