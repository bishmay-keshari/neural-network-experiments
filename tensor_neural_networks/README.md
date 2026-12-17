# Neural Networks with PyTorch — Tensor Experiments

This project builds upon my earlier scalar and matrix implementations and uses tensors and PyTorch layers.

## Requirements

Python 3 and PyTorch are required.

Install PyTorch with:

```bash
python3 -m pip install torch
```

## Installation

Navigate to the project directory:

```bash
cd neural-network-experiments/tensor_neural_networks
```

## Run Experiment

`neural_network_tensor`:

```bash
python3 neural_network_tensor.py
```

## Experiment

### 1. Tensor Neural Network — `neural_network_tensor.py`

A multilayer neural network implemented using PyTorch tensors and `nn.Module`.

- Uses two input values.
- Learns to approximate the absolute difference between the inputs.
- Uses two hidden layers with 4 neurons each.
- Implements Leaky ReLU activation in the hidden layers.
- Uses a linear output neuron.
- Uses Mean Squared Error (MSE) as the loss function.
- Implements Adam for parameter updates.
- Moves the model to CUDA when a GPU is available.
- Trains for 500 epochs using randomly generated training data.
- Evaluates the trained network using separate test data.
- Saves the trained parameters to `Tensor_model_parameters.pt`.

This experiment is about how a fully connected network can be defined and trained using PyTorch tensors and automatic differentiation.

No external dataset is required.

NOTE - The experiment generates training data and initializes parameters within the script. Results may vary between runs when random initialization or random training data is used.

## message
Thank you :D
