import argparse

from config import get_cfg_defaults


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("opts", nargs=argparse.REMAINDER)
    return parser.parse_args()


def load_config(args):
    cfg = get_cfg_defaults()
    cfg.merge_from_list(args.opts)
    return cfg
