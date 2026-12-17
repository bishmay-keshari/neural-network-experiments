# PyTorch_Modular_Neural_Network_Framework

The framework is built using PyTorch and implements the fundamental operations involved in neural network.

## Requirements

Python 3 and PyTorch are required.

### Install PyTorch with:

```bash
python3 -m pip install torch
```

Navigate to the project directory:

```bash
cd neural-network-experiments/PyTorch_modular_neural_network_framework
```

Install it in editor mode:

```bash
pip install -e .
```

The project uses `pyproject.toml` to configure its package installation.

The editable installation allows Python to locate the framework modules when running the experiment scripts.

## Running the Experiments

They can be executed from the project root using the terminal:

```bash
python -m XNOR_files.XNOR_network
python -m XNOR_files.XNOR
```

```bash
python -m Palmer_Penguins_files.Palmer_Penguins_network
python -m Palmer_Penguins_files.Palmer_Penguins
```

```bash
python -m FashionMNIST.FashionMNIST_network
python -m FashionMNIST.FashionMNIST
```

## Datasets

The data preparation module currently supports:

- **XNOR:** Generated directly inside the experiment.
- **Palmer_Penguins:** Requires the `penguins.csv` dataset file.
- **FashionMNIST:** Requires the four original IDX dataset files:

```text
train-images-idx3-ubyte
train-labels-idx1-ubyte
t10k-images-idx3-ubyte
t10k-labels-idx1-ubyte
```

The datasets are not included in this repository and must be obtained separately.

Dataset paths in `datasets.py` and the experiment scripts currently need to be configured according to the local directory structure.

## Experiments

### 1. XNOR Binary Classification

A neural network designed to learn the XNOR logical operation.

- Uses a multilayer neural network architecture.
- Implements Tanh activation functions in the hidden layers.
- Uses Sigmoid activation in the output layer.
- Uses Binary Cross-Entropy (BCE) as the loss function.
- Implements the Adam optimizer.
- Uses EMA for parameter averaging.
- Implements mini-batch training.

This experiment explores how a neural network can learn a nonlinear logical relationship.

### 2. Palmer Penguins Classification

A neural network trained to classify three species of Palmer Penguins.

- Uses a multilayer neural network architecture.
- Uses Tanh activation in the hidden layers.
- Uses Cross-Entropy as the loss function.
- Implements the Adam optimizer.
- Uses Dropout for regularization.
- Uses Early Stopping to monitor validation loss.
- Implements Exponential Moving Average (EMA) for parameter averaging.
- Evaluates the network using training, validation, and evaluation datasets.

This experiment explores multiclass classification with a small tabular dataset.

### 3. FashionMNIST Classification

A convolutional neural network designed to classify FashionMNIST images.

- Uses multiple convolutional layers.
- Uses GELU activation in the hidden layers.
- Uses max pooling and a flattened MLP output head.
- Uses Cross-Entropy as the loss function.
- Implements the Adam optimizer.
- Uses mini-batch training.
- Implements Early Stopping and Exponential Moving Average (EMA).
- Evaluates the network using training, validation, and evaluation datasets.

This experiment explores how the framework can be applied to image classification.

### 1. Neural Network Framework — `NNs.py`

Contains the main components of the neural network:

- **MLP** — handles linear layers, configurable hidden and output activations, weight and bias initialization, and dropout.
- **CNN** — handles convolutional layers, optional batch normalization, pooling, flattening, and a linear output head.

The framework also supports saving and loading trained network parameters.

### 2. Training and Evaluation — `runner.py`

Contains shared classes for training and evaluation:

- **Trainer** — manages mini-batch training, optimizer updates, device selection, validation loss, Early Stopping, and EMA.
- **Evaluator** — calculates validation or evaluation loss and performs forward passes.

These classes are independent of the MLP and CNN architectures.

### 3. Additional Features — `utility.py`

Contains additional training utilities:

- Monitors validation loss.
- Supports a configurable patience and minimum improvement value.
- Stores and restores the best network parameters.
- Tracks the model parameters and optimizer state.
- Saves the checkpoints which can be help in resume interrupted training

## message
Thank you :D
