import os

import torch
import torch.nn.functional as F

import models.optimizer as optim
from datasets.loader import get_train_dataloader, get_val_dataloader
from models.forecast import forecast
from utils.meters import AverageMeter
from utils.misc import mkdir


class Trainer:
    def __init__(self, cfg, model):
        self.cfg = cfg
        self.model = model
        self.optimizer = optim.construct_optimizer(model, cfg)
        self.train_loader = get_train_dataloader(cfg)
        self.val_loader = get_val_dataloader(cfg)
        self.cur_epoch = 0

    def train(self):
        if self.cfg.MODEL.NAME == "OLS":
            self.model.fit_ols_solutions(self.train_loader)
            self.save_best_model()
            return

        best_mae = float("inf")
        for epoch in range(self.cfg.SOLVER.START_EPOCH, self.cfg.SOLVER.MAX_EPOCH):
            self.cur_epoch = epoch
            self.train_epoch()
            if (epoch + 1) % self.cfg.TRAIN.EVAL_PERIOD == 0 or epoch + 1 == self.cfg.SOLVER.MAX_EPOCH:
                val_mae = self.eval_epoch()
                print(f"Epoch {epoch + 1}: validation MAE={val_mae:.6f}")
                if val_mae < best_mae:
                    best_mae = val_mae
                    self.save_best_model()
        print(f"Training finished. Best validation MAE: {best_mae:.6f}")

    def train_epoch(self):
        self.model.train()
        data_size = len(self.train_loader)
        loss_meter = AverageMeter("MSE")
        for iteration, inputs in enumerate(self.train_loader):
            lr = optim.get_epoch_lr(self.cur_epoch + iteration / data_size, self.cfg)
            optim.set_lr(self.optimizer, lr)
            prediction, target = forecast(self.cfg, inputs, self.model)
            loss = F.mse_loss(prediction, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            loss_meter.update(loss.item(), prediction.shape[0])
        print(f"Epoch {self.cur_epoch + 1}: training MSE={loss_meter.avg:.6f}")

    @torch.no_grad()
    def eval_epoch(self):
        self.model.eval()
        meter = AverageMeter("MAE")
        for inputs in self.val_loader:
            prediction, target = forecast(self.cfg, inputs, self.model)
            value = F.l1_loss(prediction, target)
            meter.update(value.item(), prediction.shape[0])
        return meter.avg

    def save_best_model(self):
        checkpoint = {
            "epoch": self.cur_epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        path = os.path.join(mkdir(self.cfg.TRAIN.CHECKPOINT_DIR), "checkpoint_best.pth")
        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")


def build_trainer(cfg, model):
    return Trainer(cfg, model)
