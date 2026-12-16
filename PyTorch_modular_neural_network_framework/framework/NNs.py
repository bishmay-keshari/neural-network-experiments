import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, architecture, hidden_activation=None, output_activation=None, weight_init=None, bias_init=None, dropout=0.0):
        super().__init__()

        layers = []

        for i in range (len(architecture) - 1):
            linear_layer = nn.Linear(architecture[i], architecture[i + 1])

            if weight_init is not None:
                weight_init(linear_layer.weight)
            if bias_init is not None:
                bias_init(linear_layer.bias)

            layers.append(linear_layer)

            if i < len(architecture) - 2:
                if hidden_activation is not None:
                    layers.append(hidden_activation())
                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))

            elif output_activation is not None:
                layers.append(output_activation())

        self.layers = nn.Sequential(*layers)

    def forward(self, data):
        return self.layers(data)

class CNN(nn.Module):
    def __init__(self, architecture, architecture_head, pooling=None, hidden_activation=None, output_activation=None, weight_init=None, bias_init=None, batch_norm=False, dropout=0.0):
        super().__init__()

        layers = []

        for in_channels, out_channels, kernel_size, padding in architecture:
            convolutional_layer = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, padding=padding)

            if weight_init is not None:
                weight_init(convolutional_layer.weight)
            if bias_init is not None:
                bias_init(convolutional_layer.bias)

            layers.append(convolutional_layer)

            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))

            if hidden_activation is not None:
                layers.append(hidden_activation())

            if pooling is not None:
                for kernel_pool, stride in pooling:
                    pool_layer = nn.MaxPool2d(kernel_size=kernel_pool, stride=stride)
                layers.append(pool_layer)

        layers.append(nn.Flatten())

        for i in range (len(architecture_head) - 1):
            linear_layer = nn.Linear(architecture_head[i], architecture_head[i + 1])

            if weight_init is not None:
                weight_init(linear_layer.weight)
            if bias_init is not None:
                bias_init(linear_layer.bias)

            layers.append(linear_layer)

            if i < (len(architecture_head) - 2):
                if hidden_activation is not None:
                    layers.append(hidden_activation())

                if dropout > 0.0:
                    layers.append(nn.Dropout(dropout))

            elif output_activation is not None:
                layers.append(output_activation())

            self.layers = nn.Sequential(*layers)

    def forward(self, data):
        return self.layers(data)