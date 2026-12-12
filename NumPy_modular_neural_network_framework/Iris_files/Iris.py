import numpy as np
import pathlib

from framework_files import activations
from framework_files.numpy_framework import Layer, Network
from framework_files.datasets import TabularData

network = Network([
    Layer(4, 8, activations.tanh, activations.tanh_derivative, weight_init="xavier"),
    Layer(8, 16, activations.tanh, activations.tanh_derivative, weight_init="xavier"),
    Layer(16, 8, activations.tanh, activations.tanh_derivative, weight_init="xavier"),
    Layer(8, 3, activations.softmax, activations.softmax_derivative, weight_init="xavier")
])

file_path = pathlib.Path(r"/home/bishmay/AI/data/Iris/Iris.data")

training_data, validation_data, test_data = TabularData.prepare_data(file_path=file_path)
test_input, test_target = test_data[0]
network.load("Iris_network.npz")

output = network.forward(test_input)
print(f"Output: {output}")

original_output = np.load("original_output_Iris.npy")
print("Output Match:", np.allclose(original_output, output))