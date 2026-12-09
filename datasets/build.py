import os
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")


DATASET_SPECS = {
    "ETTh1": {"file": "ETTh1.csv", "n_var": 7, "train": 0.6, "test": 0.2},
    "ETTh2": {"file": "ETTh2.csv", "n_var": 7, "train": 0.6, "test": 0.2},
    "ETTm1": {"file": "ETTm1.csv", "n_var": 7, "train": 0.6, "test": 0.2},
    "ETTm2": {"file": "ETTm2.csv", "n_var": 7, "train": 0.6, "test": 0.2},
    "exchange_rate": {"file": "exchange_rate.csv", "n_var": 8, "train": 0.7, "test": 0.2},
    "weather": {"file": "weather.csv", "n_var": 21, "train": 0.7, "test": 0.2},
}


class ForecastingDataset(Dataset):
    def __init__(self, cfg, split):
        self.split = split
        self.seq_len = cfg.DATA.SEQ_LEN
        self.label_len = cfg.DATA.LABEL_LEN
        self.pred_len = cfg.DATA.PRED_LEN
        spec = DATASET_SPECS[cfg.DATA.NAME]
        csv_path = os.path.join(cfg.DATA.BASE_DIR, cfg.DATA.NAME, spec["file"])
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"dataset file not found: {csv_path}")

        frame = pd.read_csv(csv_path)
        if frame.columns[cfg.DATA.DATE_IDX] != "date":
            raise ValueError(f"first dataset column must be 'date': {csv_path}")
        data = frame[frame.columns[1:]].values
        train_len = int(len(data) * spec["train"])
        test_len = int(len(data) * spec["test"])
        val_len = len(data) - train_len - test_len
        borders = {
            "train": (0, train_len),
            "val": (train_len - self.seq_len, train_len + val_len),
            "test": (train_len + val_len - self.seq_len, len(data)),
        }

        dates = pd.to_datetime(frame["date"])
        stamp = np.column_stack((dates.dt.month, dates.dt.day, dates.dt.weekday, dates.dt.hour))
        scaler = StandardScaler().fit(data[:train_len])
        scaled = scaler.transform(data)
        start, end = borders[split]
        self.data = scaled[start:end]
        self.stamp = stamp[start:end]
        self.test = scaled[borders["test"][0]:borders["test"][1]]

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        enc_start = index
        enc_end = enc_start + self.seq_len
        dec_start = enc_end - self.label_len
        dec_end = dec_start + self.label_len + self.pred_len
        return (
            self.data[enc_start:enc_end],
            self.stamp[enc_start:enc_end],
            self.data[dec_start:dec_end],
            self.stamp[dec_start:dec_end],
        )


def build_dataset(cfg, split):
    if cfg.DATA.NAME not in DATASET_SPECS:
        raise ValueError(f"unsupported Table 1 dataset: {cfg.DATA.NAME}")
    return ForecastingDataset(cfg, split)


def update_cfg_from_dataset(cfg, dataset_name):
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"unsupported Table 1 dataset: {dataset_name}")
    spec = DATASET_SPECS[dataset_name]
    cfg.DATA.NAME = dataset_name
    cfg.DATA.N_VAR = spec["n_var"]
    cfg.DATA.TRAIN_RATIO = spec["train"]
    cfg.DATA.TEST_RATIO = spec["test"]
    cfg.MODEL.enc_in = spec["n_var"]
    cfg.MODEL.dec_in = spec["n_var"]
    cfg.MODEL.c_out = spec["n_var"]
