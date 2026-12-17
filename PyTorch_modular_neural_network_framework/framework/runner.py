import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from framework.utility import EarlyStopping

class Trainer():

    def  __init__(self, model, ema_decay=None, patience=None, min_delta=1e-3, checkpoint=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.ema_decay = ema_decay
        self.patience = patience
        self.min_delta = min_delta
        self.train_history = []
        self.val_history = []
        self.checkpoint = checkpoint

        if self.ema_decay is not None:
            self.ema_model = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(self.ema_decay))

    def train(self, train_data, epochs, epoch_print, loss_function, optimizer, val_data=None):

        self.train_history = []
        self.val_history = []

        if self.patience is not None:
            if val_data is None:
                raise ValueError("Validation data must be provided when using early stopping.")
            elif val_data is not None:
                early_stopping = EarlyStopping(patience=self.patience, min_delta=self.min_delta)

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0
            total_samples = 0

            for batch_input, batch_target in train_data:

                batch_input = batch_input.to(self.device)
                batch_target = batch_target.to(self.device)
                batch_size = batch_input.size(0)

                optimizer.zero_grad(set_to_none=True)
                batch_output =  self.model(batch_input)

                loss = loss_function()(batch_output, batch_target)
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                loss.backward()
                optimizer.step()

                if self.ema_decay is not None:
                    self.ema_model.update_parameters(self.model)

            average_loss = total_loss / total_samples
            self.train_history.append(average_loss)

            # Validation
            if val_data is not None:

                model = self.ema_model if self.ema_decay is not None else self.model
                evaluator = Evaluator(model)
                val_loss = evaluator.evaluate(val_data, loss_function=loss_function)
                self.val_history.append(val_loss)

                if self.checkpoint is not None: 
                    self.checkpoint(model=self.model, loss=val_loss, optimizer=optimizer, epoch=epoch, ema_model=self.ema_model)

                if (epoch + 1) % epoch_print == 0:
                    print("Epoch", epoch + 1, "Loss:", average_loss, "Validation Loss:", val_loss)

                if self.patience is not None:
                    if early_stopping(val_loss, model, epoch):
                        print("Early stopping at epoch:", epoch + 1)
                        early_stopping.restore_best_parameters(model)
                        break

            else:
                if (epoch + 1) % epoch_print == 0:
                    print("Epoch", epoch + 1, "Loss:", average_loss)

                if self.checkpoint is not None: 
                    self.checkpoint(model=self.model, loss=average_loss, optimizer=optimizer, epoch=epoch, ema_model=self.ema_model)

        return self.train_history, self.val_history

    def get_model(self):

        if self.ema_decay is not None:
            return self.ema_model.module
        else:
            return self.model


class Evaluator():

    def __init__(self, model):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

    @torch.no_grad
    def evaluate(self, eval_data, loss_function):
        self.model.eval()

        total_samples = 0
        total_loss = 0.0

        for batch_input, batch_target in eval_data:
            batch_input = batch_input.to(self.device)
            batch_target = batch_target.to(self.device)
            batch_size = batch_input.size(0)

            batch_output = self.model(batch_input)
            total_samples += batch_size

            batch_loss = loss_function()(batch_output, batch_target)
            total_loss += batch_loss.item() * batch_size

        eval_loss = total_loss / total_samples

        return eval_loss

    @torch.no_grad
    def forward_pass(self, eval_data):
        self.model.eval()

        output_list = []
        target_list = []

        for batch_input, batch_target in eval_data:
            batch_input = batch_input.to(self.device)
            batch_target = batch_target.to(self.device)
            batch_output = self.model(batch_input)

            output_list.append(batch_output)
            target_list.append(batch_target)

        output = torch.cat(output_list, dim=0)
        target = torch.cat(target_list, dim=0)
        
        return output, target