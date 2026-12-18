import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from framework.NNs import MLP
from framework.runner import Trainer, Evaluator
from framework.utility import Checkpoint
from framework.datasets import Palmer_Penguins

torch.manual_seed(0)

# DATASET
file_path = Path(r"/home/bishmay/AI/data/Palmer_Penguins/penguins.csv")
train_dataset, val_dataset, eval_dataset = Palmer_Penguins.Palmer_Penguins_data(file_path=file_path)

train_data = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_data = DataLoader(val_dataset, batch_size=16, shuffle=False)
eval_data = DataLoader(eval_dataset, batch_size=16, shuffle=False)

# ARCHITECTURE
raw_model = MLP(architecture=[4, 8, 8, 3], weight_init=nn.init.xavier_uniform_, bias_init=nn.init.zeros_, hidden_activation=nn.Tanh, output_activation=None, dropout=0.2)
checkpoint = Checkpoint("/home/bishmay/AI/experiments/checkpoints/Palmer_Penguins.pt")

# TRAINING
trainer = Trainer(model=raw_model, ema_decay=0.99, patience=100, checkpoint=checkpoint)
train_history, val_history = trainer.train(train_data=train_data, epochs=1000, epoch_print=100, loss_function=nn.CrossEntropyLoss, optimizer=optim.Adam(raw_model.parameters(), lr=0.001, weight_decay=0.0001), val_data=val_data)
model = trainer.get_model()

# EVALUATION
evaluator = Evaluator(model=model)
eval_loss = evaluator.evaluate(eval_data=eval_data, loss_function=nn.CrossEntropyLoss)
output, target = evaluator.forward_pass(eval_data=eval_data)

# SAVING
torch.save(model.state_dict(), "Palmer_Penguins_parameters.pth")
torch.save(output, "original_output_Palmer_Penguins.pt")
print("Network saved!!!")