import torch
import copy

class EarlyStopping():
    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.best_parameters = None
        self.best_epoch = 0

    def __call__(self, val_loss, model, epoch):

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_parameters = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch + 1
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore_best_parameters(self, model):
        if self.best_parameters is not None:
            model.load_state_dict(self.best_parameters)
            print("Restored from epoch:", self.best_epoch)