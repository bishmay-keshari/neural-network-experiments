import torch
import os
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

class Checkpoint:
    def __init__(self, filepath):
        self.filepath = filepath
        self.best_loss = float('inf')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)

    def __call__(self, model, loss, optimizer, epoch):
        if loss < self.best_loss:
            self.best_loss = loss
            torch.save({
                "epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss": self.best_loss
            }, self.filepath)

def restore(self, model, optimizer):
    checkpoint = torch.load(self.filepath, map_location=self.device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    return checkpoint