import os

import numpy as np
import torch


class EarlyStopping:
    """
    一个通用的早停工具，支持最小化（如loss）和最大化（如accuracy）两种模式。
    """

    def __init__(self, patience=7, mode="max", delta=0, verbose=True, path='checkpoint'):
        """
        Args:
            patience (int): 在性能不再提升后，还能容忍多少个epoch。
            mode (str): 'min' 或 'max'。'min'模式下，监控指标越小越好；'max'模式下，越大越好。
            delta (float): 判断性能是否提升的最小变化量。
            verbose (bool): 是否打印状态信息。
            path (str): 保存最佳模型的路径前缀。
        """
        self.patience = patience
        self.mode = mode
        self.delta = delta
        self.verbose = verbose
        self.path = path

        self.counter = 0
        self.best_score = None
        self.early_stop = False

        if self.mode == "min":
            self.val_metric_best = np.Inf
        else:
            self.val_metric_best = -np.Inf

    def __call__(self, current_score, models):
        is_best = False
        if self.mode == "min":
            if current_score < self.val_metric_best - self.delta:
                is_best = True
        else:  # mode == "max"
            if current_score > self.val_metric_best + self.delta:
                is_best = True

        if is_best:
            self.best_score = current_score
            self.val_metric_best = current_score
            self.save_checkpoint(models)
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, models):
        if self.verbose:
            print(f'Validation metric improved. Saving models to "{self.path}_client_*.pt"...')

        for i, client_model in enumerate(models):
            model_path = f"{self.path}/client_{i}_test_best_model.pt"
            torch.save(client_model.state_dict(), model_path)