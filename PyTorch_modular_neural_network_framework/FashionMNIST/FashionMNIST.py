import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from framework.NNs import CNN
from framework.runner import Evaluator
from framework.datasets import FashionMNIST

torch.manual_seed(23)

file_path = Path(r"/home/bishmay/AI/data/FashionMNIST")
train_dataset, val_dataset, eval_dataset = FashionMNIST.FashionMNIST_data(file_path=file_path)

train_data = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_data = DataLoader(val_dataset, batch_size=32, shuffle=False)
eval_data = DataLoader(eval_dataset, batch_size=32, shuffle=False)

model = CNN(architecture=[(1,32,3,1),(32,64,3,1)], architecture_head=[2304,128,10], pooling=[(3,2)] ,weight_init=nn.init.xavier_uniform_, bias_init=nn.init.zeros_, hidden_activation=nn.GELU, output_activation=None, batch_norm=False, dropout=0.0)

model.load_state_dict(torch.load("FashionMNIST_parameters.pth"))
original_output = torch.load("original_output_FashionMNIST.pt")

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