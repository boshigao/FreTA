from datasets.build import update_cfg_from_dataset
from models.build import build_model, load_best_model
from tta.freta import build_adapter
from utils.misc import require_absolute_path, set_seeds
from utils.parser import load_config, parse_args


def main():
    cfg = load_config(parse_args())
    require_absolute_path(cfg.DATA.BASE_DIR, "DATA.BASE_DIR")
    require_absolute_path(cfg.TRAIN.CHECKPOINT_DIR, "TRAIN.CHECKPOINT_DIR")
    require_absolute_path(cfg.RESULT_DIR, "RESULT_DIR")
    update_cfg_from_dataset(cfg, cfg.DATA.NAME)
    set_seeds(cfg.SEED)
    model = load_best_model(cfg, build_model(cfg))
    build_adapter(cfg, model).adapt()


if __name__ == "__main__":
    main()
