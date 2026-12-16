import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from framework.NNs import MLP
from framework.runner import Evaluator
from framework.datasets import Palmer_Penguins

torch.manual_seed(23)

file_path = Path(r"/home/bishmay/AI/data/Palmer_Penguins/penguins.csv")
train_dataset, val_dataset, eval_dataset = Palmer_Penguins.Palmer_Penguins_data(file_path=file_path)

train_data = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_data = DataLoader(val_dataset, batch_size=16, shuffle=False)
eval_data = DataLoader(eval_dataset, batch_size=16, shuffle=False)

model = MLP(architecture=[4,8,8,3], weight_init=nn.init.xavier_uniform_, bias_init=nn.init.zeros_, hidden_activation=nn.Tanh, output_activation=None, dropout=0.2)

model.load_state_dict(torch.load("Palmer_Penguins_parameters.pth"))
original_output = torch.load("original_output_Palmer_Penguins.pt")

eval_loss = Evaluator(model).evaluate(eval_data=eval_data, loss_function=nn.CrossEntropyLoss)
output, target = Evaluator(model).forward_pass(eval_data=eval_data)

print("Target:", target, "Output:", output)
print("Evaluation Loss:", eval_loss)

# ACCURACY
pred_class = torch.argmax(output, dim=1)
tar_class = torch.argmax(target, dim=1)
accuracy = torch.mean((pred_class == tar_class).float())
print("Accuracy:", accuracy)
print("Output Match:", torch.allclose(output, original_output))