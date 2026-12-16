import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from framework.NNs import MLP
from framework.runner import Trainer, Evaluator

torch.manual_seed(23)

# DATASET
input_data = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
target = torch.tensor([[1.0], [0.0], [0.0], [1.0]], dtype=torch.float32)

dataset = TensorDataset(input_data, target)
train_data = DataLoader(dataset, batch_size=2, shuffle=True)
eval_data = DataLoader(dataset, batch_size=2, shuffle=False)

# MODEL
raw_model = MLP(architecture=[2,4,4,1], weight_init=nn.init.xavier_uniform_, bias_init=nn.init.zeros_, hidden_activation=nn.Tanh, output_activation=nn.Sigmoid)

# TRAINING
trainer = Trainer(model=raw_model, ema_decay=0.99)
train_history = trainer.train(train_data=train_data, epochs=1000, epoch_print=100, loss_function=nn.BCELoss, optimizer=optim.Adam(raw_model.parameters(), lr=0.01, weight_decay=0.0001))
model = trainer.get_model()

# EVALUATION
evaluator = Evaluator(model=model)
eval_loss = evaluator.evaluate(eval_data=eval_data, loss_function=nn.BCELoss)
output, target = evaluator.forward_pass(eval_data=eval_data)

# SAVING
torch.save(model.state_dict(), "XNOR_parameters.pth")
torch.save(output, "original_output_XNOR.pt")
print("Network saved!!!")