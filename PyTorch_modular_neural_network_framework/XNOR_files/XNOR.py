import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from framework.NNs import MLP
from framework.runner import Evaluator

torch.manual_seed(23)

input_data = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
target = torch.tensor([[1.0], [0.0], [0.0], [1.0]], dtype=torch.float32)

dataset = TensorDataset(input_data, target)
eval_data = DataLoader(dataset, batch_size=2, shuffle=False)

model = MLP(architecture=[2,4,4,1], weight_init=nn.init.xavier_uniform_, bias_init=nn.init.zeros_, hidden_activation=nn.Tanh, output_activation=nn.Sigmoid)

model.load_state_dict(torch.load("XNOR_parameters.pth"))
original_output = torch.load("original_output_XNOR.pt")

eval_loss = Evaluator(model).evaluate(eval_data=eval_data, loss_function=nn.BCELoss)
output, target = Evaluator(model).forward_pass(eval_data=eval_data)

print("Target:", target, "Output:", output)
print("Evaluation Loss:", eval_loss)

# ACCURACY
pred_class = (output >= 0.5)
accuracy = torch.mean((pred_class == target).float())
print("Accuracy:", accuracy)
print("Output Match:", torch.allclose(output, original_output))