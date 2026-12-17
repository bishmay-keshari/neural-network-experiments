import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(23)

# DATASET
scale = 100
train_data = []
for _ in range(100):
    x = torch.randint(1, 100, size=(1, 2))
    target = torch.tensor([[abs(x[0, 0] - x[0, 1])]])
    train_data.append((x/scale, target/scale))

test_data = []
for _ in range(100):
    x = torch.randint(101, 151, size=(1, 2))
    target = torch.tensor([[abs(x[0, 0] - x[0, 1])]])
    test_data.append((x/scale, target/scale))

# MODEL
class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(2, 4),
            nn.LeakyReLU(),

            nn.Linear(4, 4),
            nn.LeakyReLU(),

            nn.Linear(4, 1)
        )

        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity='leaky_relu')
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x)

model = Model()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_function = nn.MSELoss()

for epoch in range(500):
    model.train()

    total_loss = 0.0
    total_samples = 0
    
    for x, target in train_data:
        optimizer.zero_grad()

        output = model(x)
        loss = loss_function(output, target)
        total_loss += loss.item()

        loss.backward()
        optimizer.step()

    average_loss = total_loss / len(train_data)
    if (epoch + 1) % 100 == 0:
        print("Epoch:", epoch + 1, "Train Loss:", average_loss)

for x, target in train_data:

    output = model(x)
    loss = loss_function(output, target)

    print("Input:", x * scale, "Target:", target * scale, "Prediction:", output * scale)
    print("Loss:", loss.item())

with torch.no_grad():
    model.eval()
    for x, target in test_data:
    
        output = model(x)
        loss = loss_function(output, target)

    test_loss = total_loss / len(test_data)
    print("Test Loss:", test_loss)

torch.save(model.state_dict(), "Tensor_model_parameters.pt")
print("Model Saved!")