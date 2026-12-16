import torch
import csv
import struct
from torch.utils.data import TensorDataset

class Palmer_Penguins:
    @staticmethod
    def load_Palmer_Penguins(file_path):
        features = []
        labels = []

        label_map = {
            'Adelie': 0,
            'Chinstrap': 1,
            'Gentoo': 2
        }

        with open(file_path, 'r', encoding='utf-8') as file:
            reader = csv.reader(file)
            header = next(reader, None)

            for row in reader:
                if not row or 'NA' in row:
                    continue

                features.append([float(x) for x in row[2:6]])
                labels.append(label_map[row[0]])

        input_data = torch.tensor(features, dtype=torch.float32)
        target = torch.nn.functional.one_hot(torch.tensor(labels), len(label_map)).float()

        return input_data, target, label_map

    @staticmethod
    def Palmer_Penguins_data(file_path):

        # READ DATASET
        input_data, target, label_map = Palmer_Penguins.load_Palmer_Penguins(file_path=file_path)

        # SPLIT DATASET
        rng = torch.Generator().manual_seed(23)

        train_indices = []
        val_indices = []
        eval_indices = []

        target_labels = torch.argmax(target, dim=1)

        for class_label in range(len(label_map)):

            class_indices = torch.where(target_labels == class_label)[0]
            perm = torch.randperm(len(class_indices), generator=rng)
            indices = class_indices[perm]

            n = len(class_indices)
            start_slice = int(n * 0.70)
            stop_slice = start_slice + int(n * 0.15)
        
            train_indices.extend(indices[:start_slice])
            val_indices.extend(indices[start_slice:stop_slice])
            eval_indices.extend(indices[stop_slice:])

        train_indices = torch.tensor(train_indices, dtype=torch.long)
        val_indices = torch.tensor(val_indices, dtype=torch.long)
        eval_indices = torch.tensor(eval_indices, dtype=torch.long)

        x_train_input = input_data[train_indices]
        x_val_input = input_data[val_indices]
        x_eval_input = input_data[eval_indices]

        std_x = torch.std(x_train_input, dim=0)
        mean = torch.mean(x_train_input, dim=0)
        std = torch.where(std_x == 0, torch.tensor(1.0), std_x)

        train_input = (x_train_input - mean) / std
        train_target = target[train_indices]

        val_input = (x_val_input - mean) / std
        val_target = target[val_indices]

        eval_input = (x_eval_input - mean) / std
        eval_target = target[eval_indices]

        train_dataset = TensorDataset(train_input, train_target)
        val_dataset = TensorDataset(val_input, val_target)
        eval_dataset = TensorDataset(eval_input, eval_target)

        return train_dataset, val_dataset, eval_dataset

class FashionMNIST:

    @staticmethod
    def load_FashionMNIST_images(file_path):
        with open(file_path, "rb") as file:
            magic_number, number_images, rows, columns = struct.unpack(">IIII", file.read(16))

            if magic_number != 2051:
                raise ValueError(f"Invalid magic number {magic_number} in FashionMNIST image file: {file_path}")

            images = torch.frombuffer(bytearray(file.read()), dtype=torch.uint8).reshape(number_images, 1, rows, columns)

        return images

    @staticmethod
    def load_FashionMNIST_labels(file_path):
        with open(file_path, "rb") as file:
            magic_number, number_labels = struct.unpack(">II", file.read(8))

            if magic_number != 2049:
                raise ValueError(f"Invalid magic number {magic_number} in MNIST label file: {file_path}")

            labels = torch.frombuffer(bytearray(file.read()), dtype=torch.uint8)

            if len(labels) != number_labels:
                raise ValueError(f"Expected {number_labels} labels, but got {len(labels)} in FashionMNIST label file: {file_path}")

        return labels

    @staticmethod
    def FashionMNIST_data(file_path, flatten=False):
        data_path = {
            "train_input_path": file_path / "train-images-idx3-ubyte",
            "train_target_path": file_path / "train-labels-idx1-ubyte",
            "eval_input_path": file_path / "t10k-images-idx3-ubyte",
            "eval_target_path": file_path / "t10k-labels-idx1-ubyte"
        }

        # READ DATASET
        z_train_input = FashionMNIST.load_FashionMNIST_images(data_path["train_input_path"])
        z_train_target = FashionMNIST.load_FashionMNIST_labels(data_path["train_target_path"])

        z_eval_input = FashionMNIST.load_FashionMNIST_images(data_path["eval_input_path"])
        z_eval_target = FashionMNIST.load_FashionMNIST_labels(data_path["eval_target_path"])

        # SHUFFLING & SPLITTING
        rng = torch.Generator().manual_seed(0)

        train_indices = torch.randperm(len(z_train_input), generator=rng)
        eval_indices = torch.randperm(len(z_eval_input),generator=rng)

        train_input_indices = z_train_input[train_indices]
        train_target_indices = z_train_target[train_indices]

        x_train_input = train_input_indices[:50000]
        x_train_target = train_target_indices[:50000]

        x_val_input = train_input_indices[50000:]
        x_val_target = train_target_indices[50000:]

        x_eval_input = z_eval_input[eval_indices]
        x_eval_target = z_eval_target[eval_indices]

        train_input = x_train_input.float() / 255.0
        train_target = torch.nn.functional.one_hot(x_train_target.long(), num_classes=10).to(torch.float32)

        val_input = x_val_input.float() / 255.0
        val_target = torch.nn.functional.one_hot(x_val_target.long(), num_classes=10).to(torch.float32)

        eval_input = x_eval_input.float() / 255.0
        eval_target = torch.nn.functional.one_hot(x_eval_target.long(), num_classes=10).to(torch.float32)

        if flatten:
            train_input = train_input.reshape(train_input.size(0) - 1)
            val_input = val_input.reshape(val_input.size(0) - 1)
            eval_input = eval_input.reshape(eval_input.size(0) - 1)

        train_data = TensorDataset(train_input, train_target)
        val_data = TensorDataset(val_input, val_target)
        eval_data = TensorDataset(eval_input, eval_target)

        return train_data, val_data, eval_data
