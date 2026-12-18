import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path

from framework.NNs import CNN
from framework.runner import Trainer, Evaluator
from framework.utility import Checkpoint
from framework.datasets import FashionMNIST

torch.manual_seed(23)

# DATASET
file_path = Path(r"/home/bishmay/AI/data/FashionMNIST")
train_dataset, val_dataset, eval_dataset = FashionMNIST.FashionMNIST_data(file_path=file_path)

train_data = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_data = DataLoader(val_dataset, batch_size=32, shuffle=False)
eval_data = DataLoader(eval_dataset, batch_size=32, shuffle=False)

# ARCHITECTURE
raw_model = CNN(architecture=[(1,32,3,1),(32,64,3,1)], architecture_head=[2304,128,10], pooling=[(3,2)] ,weight_init=nn.init.xavier_uniform_, bias_init=nn.init.zeros_, hidden_activation=nn.GELU, output_activation=None, batch_norm=False, dropout=0.0)
checkpoint = Checkpoint("/home/bishmay/AI/experiments/checkpoints/FashionMNIST.pt")

# TRAINING
trainer = Trainer(model=raw_model, ema_decay=0.99, patience=5, checkpoint=checkpoint)
train_history, val_history = trainer.train(train_data=train_data, epochs=30, epoch_print=1, loss_function=nn.CrossEntropyLoss, optimizer=optim.Adam(raw_model.parameters(), lr=0.001, weight_decay=0.0001),val_data=val_data)
model = trainer.get_model()

# EVALUATION
evaluator = Evaluator(model=model)
eval_loss = evaluator.evaluate(eval_data=eval_data, loss_function=nn.CrossEntropyLoss)
output, target = evaluator.forward_pass(eval_data=eval_data)

print("Target:", target, "Output:", output)
print("Evaluation Loss:", eval_loss)

# SAVING
torch.save(model.state_dict(), "FashionMNIST_parameters.pth")
torch.save(output, "original_output_FashionMNIST.pt")
print("Network saved!!!")