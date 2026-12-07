import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchmetrics.classification import (MulticlassAccuracy, MulticlassPrecision, MulticlassRecall, MulticlassAUROC,
                                         BinaryAccuracy, BinaryAUROC)

__author__ = "Moh'd Khier Al Kfari"
__copyright__ = "Copyright (C) 2024 Moh'd Khier Al Kfari"

"""
Complementing the work of Al Kfari, Moh'D. Khier, and Lüdtke, Stefan: Domain Adaptation in Human Activity Recognition through Self-Training

This implementation is built upon and inspired by the work of Tang et al. in SelfHAR: Improving Human Activity Recognition through Self-training with Unlabeled Data.

@article{10.1145/3675094.3678465,
  author = {Al Kfari, Moh'D. Khier and Lüdtke, Stefan},
  title = {Domain Adaptation in Human Activity Recognition through Self-Training},
  year = {2024},
  issue_date = {2024},
  publisher = {Association for Computing Machinery},
  address = {New York, NY, USA},
  journal = {Companion of the 2024 on ACM International Joint Conference on Pervasive and Ubiquitous Computing},
  doi = {10.1145/3675094.3678465},
  abstract = {We investigate domain adaptation for Human Activity Recognition (HAR), where a model trained on one dataset (source) is applied to another dataset (target) with different characteristics. Specifically, we focus on evaluating the performance of SelfHAR, a recently introduced semi-supervised learning framework rooted in self-training. Unlike typical semi-supervised approaches that leverage unlabeled data to enhance model performance on a labeled dataset, our investigation centers on evaluating the performance gain on the unlabeled target data.

Our findings indicate that the SelfHAR algorithm can achieve performance levels nearly equivalent to supervised learning, achieving an F1 score of approximately 0.8 across datasets from different environments, even without labels for the target dataset. Furthermore, our approach consistently enhances performance compared to models trained solely on the source dataset, demonstrating its efficacy in adapting HAR models to diverse environmental conditions.},
  keywords = {domain adaptation, human activity recognition, self-training, semi-supervised learning, transfer learning}
}

Access to Article:
    https://doi.org/10.1145/3675094.3678465

Contact: mohd.kfari@uni-rostock.de

Copyright (C) 2024 M. K. Al Kfari

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program. If not, see <https://www.gnu.org/licenses/>.
"""


def set_random_seed(seed=42):
    """Sets seed for PyTorch, NumPy, and Python's random module."""
    print(f"Setting seed: {seed}")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    # For deterministic behavior (may affect performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = False
    # torch.backends.cudnn.benchmark = True

def get_model_output_size(model, input_shape, batch_size=32):
    """
    Get the output size of a PyTorch model given an input shape.

    Parameters:
        model (torch.nn.Module): The PyTorch model.
        input_shape (tuple): The input shape as (num_channels, sequence_length).

    Returns:
        torch.Size: The output size of the model.
    """
    # Move the model to the appropriate device (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Create dummy input with batch size
    num_channels = input_shape[1]  # Extract number of channels from input shape
    sequence_length = input_shape[0]  # Extract sequence length from input shape

    # dummy_input = torch.randn(batch_size, sequence_length, num_channels).to(device)
    dummy_input = torch.randn(input_shape).to(device)

    # Pass the dummy input tensor through the model
    output = model(dummy_input)

    # Return the output size
    return output.size()[2]

def create_1d_conv_core_model_bb2(input_shape, model_name="base_model", use_standard_max_pooling=False,
                              testing_consistency_evaluation=False):
    """
    Create the base model for activity recognition
    Reference (TPN model):
        Saeed, A., Ozcelebi, T., & Lukkien, J. (2019). Multi-task self-supervised learning for human activity detection.
        Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies, 3(2), 1-30.
    Architecture:
        Input
        -> Conv 1D: 32 filters, 24 kernel_size, relu, L2 regularizer
        -> Dropout: 10%
        -> Conv 1D: 64 filters, 16 kernel_size, relu, L2 regularizer
        -> Dropout: 10%
        -> Conv 1D: 96 filters, 8 kernel_size, relu, L2 regularizer
        -> Dropout: 10%
        -> Global Maximum Pooling 1D or Standard Max Pooling + Reshape

    Parameters:
        input_shape
            the input shape for the model, should be (window_size, num_channels)

    Returns:
        model (nn.Module)
    """

    class Conv1DCoreModel(nn.Module):
        def __init__(self):
            super(Conv1DCoreModel, self).__init__()
            dropout_probability = 0.1
            # Convolutional layers
            self.conv1 = nn.Conv1d(
                in_channels=input_shape[1],
                out_channels=32,
                kernel_size=24,
                padding='same'
            )
            self.conv2 = nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=16,
                padding='same'
            )
            self.conv3 = nn.Conv1d(
                in_channels=64,
                out_channels=96,
                kernel_size=8,
                padding='same'
            )

            # Dropout
            # self.dropout = nn.Dropout(0.1)
            self.dropout = nn.Dropout(dropout_probability)

            # Pooling layers
            self.use_standard_max_pooling = use_standard_max_pooling

        def forward(self, x):
            # Ensure batch dimension is present (avoid accidental squeezing)
            if x.dim() == 2:  # If input is (window_size, num_channels), add batch dim
                x = x.unsqueeze(0)
            # if x.dim() == 3:  # If input is (window_size, num_channels), add batch dim
            #     x = x.squeeze(0)

            # x = x.permute(1, 0)  # Change to (batch_size, num_channels, window_size)
            x = x.permute(0, 2, 1)  # Ensure (batch_size, num_channels, window_size)

            x = F.relu(self.conv1(x))
            x = self.dropout(x)

            x = F.relu(self.conv2(x))
            x = self.dropout(x)

            x = F.relu(self.conv3(x))
            x = self.dropout(x)

            if self.use_standard_max_pooling:
                # Standard max pooling over the entire window size (valid padding)
                x = F.max_pool1d(x, kernel_size=x.size(-1))
                # x = torch.flatten(x, start_dim=1)  # Reshape to remove the singleton dimension
            else:
                # Global max pooling to reduce the time dimension to 1
                x = F.adaptive_max_pool1d(x, output_size=1)
                # x = torch.flatten(x, start_dim=1)  # Reshape to remove the singleton dimension

            # if x.dim() == 2:
            #     x = x.squeeze(1)
            # x = x.permute(1, 0)
            x = x.permute(0, 2, 1)  # Ensure (batch_size, num_channels, window_size)

            return x

    return Conv1DCoreModel()

def create_1d_conv_core_model(input_shape, model_name="base_model", use_standard_max_pooling=False,
                              testing_consistency_evaluation=False):
    """
    Create the base 1D convolutional core model for activity recognition.

    This version replaces the original TPN-style Conv1D stack with the CNN backbone
    (as defined in models.py). The CNN outputs a flattened feature vector which is
    then reshaped to (batch_size, 1, feature_dim) to stay compatible with the rest
    of the Self-HAR code, in particular get_model_output_size() and the heads.

    Args:
        input_shape (tuple):
            Input shape for the model as (window_size, num_channels).
        model_name (str):
            Kept for backward compatibility (unused).
        use_standard_max_pooling (bool):
            Kept for backward compatibility (unused for CNN backbone).
        testing_consistency_evaluation (bool):
            Kept for backward compatibility (unused for CNN backbone).

    Returns:
        nn.Module: Core model mapping input windows to feature representations with
                   shape (batch_size, 1, feature_dim).
    """

    # ------------------------------------------------------------------
    # CNN config object (matches expectations of CNN in models.py)
    # ------------------------------------------------------------------
    class CNNConfig:
        """
        Lightweight configuration container for the CNN backbone.
        """
        def __init__(self,
                     input_channels,
                     mid_channels,
                     final_out_channels,
                     kernel_size,
                     stride,
                     dropout,
                     features_len):
            self.input_channels = input_channels
            self.mid_channels = mid_channels
            self.final_out_channels = final_out_channels
            self.kernel_size = kernel_size
            self.stride = stride
            self.dropout = dropout
            self.features_len = features_len

    # ------------------------------------------------------------------
    # CNN backbone (copied from models.py, unchanged)
    # ------------------------------------------------------------------
    # remove max pooling
    # add the dropout for all
    # make the kernel_size=24, to all to 5
    class CNN(nn.Module):
        def __init__(self, configs):
            super(CNN, self).__init__()

            self.conv_block1 = nn.Sequential(
                nn.Conv1d(configs.input_channels, configs.mid_channels, kernel_size=configs.kernel_size,
                          stride=configs.stride, bias=False, padding=(configs.kernel_size // 2)),
                nn.BatchNorm1d(configs.mid_channels),
                nn.ReLU(),
                # nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
                nn.Dropout(configs.dropout)
            )

            self.conv_block2 = nn.Sequential(
                # nn.Conv1d(configs.mid_channels, configs.mid_channels * 2, kernel_size=8, stride=1, bias=False,
                nn.Conv1d(configs.mid_channels, configs.mid_channels * 2, kernel_size=5, stride=1, bias=False,
                          padding=(configs.kernel_size // 2)),
                nn.BatchNorm1d(configs.mid_channels * 2),
                nn.ReLU(),
                # nn.MaxPool1d(kernel_size=2, stride=2, padding=1)
                nn.Dropout(configs.dropout)
            )

            self.conv_block3 = nn.Sequential(
                # nn.Conv1d(configs.mid_channels * 2, configs.final_out_channels, kernel_size=8, stride=1, bias=False,
                nn.Conv1d(configs.mid_channels * 2, configs.final_out_channels, kernel_size=5, stride=1, bias=False,
                          padding=(configs.kernel_size // 2)),
                nn.BatchNorm1d(configs.final_out_channels),
                nn.ReLU(),
                # nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
                nn.Dropout(configs.dropout)
            )

            self.adaptive_pool = nn.AdaptiveAvgPool1d(configs.features_len)

        def forward(self, x_in):
            x = self.conv_block1(x_in)
            x = self.conv_block2(x)
            x = self.conv_block3(x)
            x = self.adaptive_pool(x)

            x_flat = x.reshape(x.shape[0], -1)
            return x_flat

    # ------------------------------------------------------------------
    # Wrapper to adapt shapes to Self-HAR expectations
    # ------------------------------------------------------------------
    class CNNSelfHARCoreModel(nn.Module):
        """
        Wrapper around the CNN backbone to:

        - Adapt input shape from (batch, window, channels) to (batch, channels, window)
        - Handle single-sample 2D inputs (window, channels) from get_model_output_size()
        - Return (batch, 1, feature_dim) so the rest of Self-HAR code remains unchanged.
        """
        def __init__(self, cnn_configs):
            super(CNNSelfHARCoreModel, self).__init__()
            self.cnn_backbone = CNN(cnn_configs)

        def forward(self, x):
            # x can be:
            #   (window_size, num_channels)           -> single sample (no batch dim)
            #   (batch_size, window_size, num_channels) -> batch
            if x.dim() == 2:
                # (window_size, num_channels) -> (1, window_size, num_channels)
                x = x.unsqueeze(0)

            # Convert to (batch_size, num_channels, window_size) for Conv1d
            # Current: (batch_size, window_size, num_channels)
            x = x.permute(0, 2, 1)

            # CNN backbone returns (batch_size, feature_dim)
            feats = self.cnn_backbone(x)

            # Reshape to (batch_size, 1, feature_dim) to stay compatible with
            # get_model_output_size() and classification heads.
            feats = feats.unsqueeze(1)

            return feats

    # ------------------------------------------------------------------
    # Instantiate config and core model
    # ------------------------------------------------------------------
    window_size, num_channels = input_shape  # window_size is currently unused for CNN

    # Hyperparameters for CNN backbone:
    # - mid_channels / final_out_channels chosen to match original SelfHAR scale
    # - kernel_size kept at 24 (large receptive field on the first layer)
    # - features_len = 1 so the temporal dimension is pooled to one step
    cnn_configs = CNNConfig(
        input_channels=num_channels,
        mid_channels=64,
        final_out_channels=96,
        kernel_size=5,

        # mid_channels=32,
        # final_out_channels=96,
        # kernel_size=24,
        stride=1,
        dropout=0.1,
        features_len=1,
    )

    return CNNSelfHARCoreModel(cnn_configs)

def extract_core_model(composite_model):
    """
    Extract the core model from a composite PyTorch model.

    Parameters:
        composite_model (torch.nn.Module): The composite model containing multiple layers or submodules.

    Returns:
        torch.nn.Module: The core model, typically the second submodule (index 1).
    """
    return list(composite_model.children())[0]

def extract_har_model(multitask_model, optimizer, output_index=-1, model_name="har", num_classes=10):
    """
    Extract the HAR (Human Activity Recognition) model from a multitask PyTorch model.

    Parameters:
        multitask_model (torch.nn.Module): The multitask model containing multiple outputs.
        optimizer (torch.optim.Optimizer): The optimizer to be used for the extracted model.
        output_index (int): Index of the desired output from the multitask model. Defaults to -1 (last output).
        model_name (str): Name for the extracted model.
        num_classes (int): Number of classes for classification.

    Returns:
        dict: The extracted HAR model, optimizer, loss function, and metrics.
    """
    class HARModel(nn.Module):
        def __init__(self, multitask_model):
            super(HARModel, self).__init__()
            self.core_model = multitask_model.core_model  # Extract base conv layers
            self.har_head = multitask_model.har_head  # Extract only HAR head

        def forward(self, x):
            features = self.core_model(x)  # Get shared features
            har_output = self.har_head(features)  # Only forward through HAR head
            if har_output.dim() == 3:  # If input is (window_size, num_channels), add batch dim
                har_output = har_output.squeeze(1)
            return har_output  # Return only HAR output

    # Create an instance of the HARModel
    har_model = HARModel(multitask_model)

    # Define loss function
    loss_fn = nn.CrossEntropyLoss()

    # Define metrics using torchmetrics
    metrics = {
        "categorical_accuracy": MulticlassAccuracy(num_classes=num_classes),
        "precision": MulticlassPrecision(num_classes=num_classes, average="macro"),
        "recall": MulticlassRecall(num_classes=num_classes, average="macro"),
        "auc": MulticlassAUROC(num_classes=num_classes)
    }

    # Compile the model
    compiled_model = {
        "model": har_model,
        "optimizer": optimizer,
        "loss_fn": loss_fn,
        "metrics": metrics,
    }

    return compiled_model

def set_freeze_layers(model, num_freeze_layer_index=None):
    """
    This function allows you to control the trainable status of layers in a neural network model.

    Parameters:
    - model: The neural network model whose layers' trainable status you want to modify.
    - num_freeze_layer_index: An optional integer that specifies the index of the last layer to be frozen.
      If not provided (None), all layers in the model will be frozen (set as non-trainable).

    If num_freeze_layer_index is None, this function will freeze all layers in the model by setting their trainable
    attribute to False.

    If num_freeze_layer_index is provided, this function will freeze all layers before the specified index and
    make all layers at or after that index trainable (trainable=True).

    Note that setting layers as non-trainable is useful for transfer learning, fine-tuning, or when you want to
    keep pre-trained weights fixed while training only the subsequent layers.

    Usage:
    - To freeze all layers in the model:
      set_freeze_layers(model)

    - To freeze all layers up to a specific index and make the rest trainable:
      set_freeze_layers(model, num_freeze_layer_index=5)

    - To make all layers trainable (not freezing any):
      set_freeze_layers(model, num_freeze_layer_index=0)
    """

    if num_freeze_layer_index is None:
        # If num_freeze_layer_index is not provided, freeze all layers in the model.
        for layer in model.children():
            for param in layer.parameters():
                param.requires_grad = False
    else:
        # If num_freeze_layer_index is provided, freeze layers before the specified index and make the rest trainable.
        for i, layer in enumerate(model.children()):
            for param in layer.parameters():
                param.requires_grad = i >= num_freeze_layer_index

def attach_full_har_classification_head(core_model, output_shape, input_shape, optimizer=torch.optim.Adam,
                                        learning_rate=0.001, num_units=1024, model_name="HAR", num_classes=10):
    """
    Create a full 2-layer classification model from the base model, using activations from an intermediate layer with
    partial freezing
    Architecture:
        core_model
        -> Dense: 1024 units
        -> ReLU
        -> Dense: output_shape units
        -> Softmax

    Optimizer: Adam
    Loss: Categorical Cross entropy
    Parameters:
        core_model
            the core model from which the activations are extracted

        output_shape
            number of output classification categories
        input_shape (tuple)
            The input shape as (num_channels, sequence_length).
        model_name
            name of the output model
        learning_rate
            learning rate for the optimizer
        num_units
            number of units in the dense layer

    Returns:
        trainable_model (dict)
    """

    class FullHARModel(nn.Module):
        def __init__(self, core_model, num_units, output_shape, input_shape):
            super(FullHARModel, self).__init__()
            self.core_model = core_model
            self.dense1 = nn.Linear(get_model_output_size(core_model, input_shape), num_units)
            self.dense2 = nn.Linear(num_units, output_shape)

        def forward(self, x):
            x = self.core_model(x)
            x = F.relu(self.dense1(x))
            x = self.dense2(x)
            # x = x.permute(0, 2, 1)
            if x.dim() == 3:  # If input is (window_size, num_channels), add batch dim
                # x = x.squeeze(2)
                x = x.squeeze(1)

            # x = F.softmax(self.dense2(x), dim=-1)
            return x

    # Initialize the full model
    full_model = FullHARModel(core_model, num_units, output_shape, input_shape)

    # Define optimizer
    optimizer_instance = optimizer(full_model.parameters(), lr=learning_rate)

    # Define loss function
    loss_fn = nn.CrossEntropyLoss()

    # Define metrics using torchmetrics
    metrics = {
        "categorical_accuracy": MulticlassAccuracy(num_classes=num_classes),
        "precision": MulticlassPrecision(num_classes=num_classes, average="macro"),
        "recall": MulticlassRecall(num_classes=num_classes, average="macro"),
        "auc": MulticlassAUROC(num_classes=num_classes)
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_model = full_model.to(device)
    trainable_model = {
        "model": full_model,
        "optimizer": optimizer_instance,
        "loss_fn": loss_fn,
        "metrics": metrics
    }

    return trainable_model

def attach_linear_classification_head(core_model, output_shape, input_shape, optimizer=torch.optim.SGD,
                                      learning_rate=0.03, model_name="Linear"):
    """
    Create a linear classification model from the base model, using activations from an intermediate layer.
    Architecture:
        core_model
        -> Dense: output_shape units
        -> Softmax

    Optimizer: SGD
    Loss: CategoricalCrossentropy

    Parameters:
        core_model
            the core model from which the activations are extracted

        output_shape
            number of output classification categories
    input_shape(tuple)
        The input shape as (num_channels, sequence_length).

    Returns:
        trainable_model (dict)
    """

    class LinearClassificationHead(nn.Module):
        def __init__(self, core_model, output_shape, input_shape):
            super(LinearClassificationHead, self).__init__()
            self.core_model = core_model
            self.dense = nn.Linear(get_model_output_size(core_model, input_shape), output_shape)

        def forward(self, x):
            x = self.core_model(x)
            # x = F.softmax(self.dense(x), dim=-1)
            x = self.dense(x)
            # x = x.permute(0, 2, 1)
            if x.dim() == 3:  # If input is (window_size, num_channels), add batch dim
                # x = x.squeeze(2)
                x = x.squeeze(1)

            return x

    # Initialize the model
    full_model = LinearClassificationHead(core_model, output_shape, input_shape)

    # Define optimizer
    optimizer_instance = optimizer(full_model.parameters(), lr=learning_rate)

    # Define loss function
    loss_fn = nn.CrossEntropyLoss()

    # Define metrics using torchmetrics
    metrics = {
        "categorical_accuracy": MulticlassAccuracy(num_classes=output_shape),
        "precision": MulticlassPrecision(num_classes=output_shape, average="macro"),
        "recall": MulticlassRecall(num_classes=output_shape, average="macro"),
        "auc": MulticlassAUROC(num_classes=output_shape)
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_model = full_model.to(device)
    # Compile the model
    trainable_model = {
        "model": full_model,
        "optimizer": optimizer_instance,
        "loss_fn": loss_fn,
        "metrics": metrics
    }

    return trainable_model

class StackedTransformHeads(nn.Module):
    def __init__(self, input_features, output_tasks, reset_parameters=True):
        super(StackedTransformHeads, self).__init__()
        self.output_tasks = list(output_tasks)
        self.task_to_index = {task: index for index, task in enumerate(self.output_tasks)}
        self.first_weight = nn.Parameter(torch.empty(len(self.output_tasks), 256, input_features))
        self.first_bias = nn.Parameter(torch.empty(len(self.output_tasks), 256))
        self.second_weight = nn.Parameter(torch.empty(len(self.output_tasks), 1, 256))
        self.second_bias = nn.Parameter(torch.empty(len(self.output_tasks), 1))
        if reset_parameters:
            self.reset_parameters_like_module_dict()

    def reset_parameters_like_module_dict(self):
        for index in range(len(self.output_tasks)):
            dense1 = nn.Linear(self.first_weight.shape[2], 256)
            dense2 = nn.Linear(256, 1)
            with torch.no_grad():
                self.first_weight[index].copy_(dense1.weight)
                self.first_bias[index].copy_(dense1.bias)
                self.second_weight[index].copy_(dense2.weight)
                self.second_bias[index].copy_(dense2.bias)

    def forward(self, x):
        hidden = torch.einsum("bsf,huf->bshu", x, self.first_weight) + self.first_bias.view(1, 1, *self.first_bias.shape)
        hidden = F.relu(hidden)
        logits = torch.einsum("bshu,hou->bsho", hidden, self.second_weight) + self.second_bias.view(1, 1, *self.second_bias.shape)
        probabilities = torch.sigmoid(logits)
        return {
            task: probabilities[:, :, index, :]
            for task, index in self.task_to_index.items()
        }


def copy_module_dict_heads_to_stacked(module_dict, stacked_heads):
    with torch.no_grad():
        for index, task in enumerate(stacked_heads.output_tasks):
            head = module_dict[task]
            stacked_heads.first_weight[index].copy_(head[0].weight)
            stacked_heads.first_bias[index].copy_(head[0].bias)
            stacked_heads.second_weight[index].copy_(head[2].weight)
            stacked_heads.second_bias[index].copy_(head[2].bias)
    return stacked_heads


def attach_multitask_transform_head(core_model, output_tasks, input_shape, optimizer=torch.optim.Adam, learning_rate=0.001,
                                    with_har_head=False, har_output_shape=None, num_units_har=1024,
                                    model_name="multitask_transform", use_stacked_transform_heads=False):
    """
    Create a multitask classification model with an optional HAR classification head.

    Parameters:
        core_model
            the base model from which the activations are extracted
        output_tasks
            list of task names for multitask classification
        optimizer
            optimizer to be used for the model
        learning_rate
            learning rate for the optimizer
        with_har_head
            boolean flag to indicate if a HAR head is to be added
        har_output_shape
            number of classes for HAR classification
        num_units_har
            number of units in the HAR dense layer
        input_shape(tuple)
            The input shape as (num_channels, sequence_length).

    Returns:
        trainable_model (dict)
    """

    class MultitaskTransformHead(nn.Module):
        def __init__(self, core_model, output_tasks, with_har_head, har_output_shape, num_units_har, input_shape):
            super(MultitaskTransformHead, self).__init__()
            self.core_model = core_model
            self.output_tasks = list(output_tasks)
            output_size = get_model_output_size(core_model, input_shape)
            self.use_stacked_transform_heads = use_stacked_transform_heads
            module_dict_heads = nn.ModuleDict({
                task: nn.Sequential(
                    nn.Linear(output_size, 256),
                    nn.ReLU(),
                    nn.Linear(256, 1),
                    nn.Sigmoid()
                ) for task in output_tasks
            })
            if use_stacked_transform_heads:
                self.task_heads = StackedTransformHeads(output_size, output_tasks, reset_parameters=False)
                copy_module_dict_heads_to_stacked(module_dict_heads, self.task_heads)
            else:
                self.task_heads = module_dict_heads
            self.with_har_head = with_har_head
            if with_har_head:
                self.har_head = nn.Sequential(
                    nn.Linear(output_size, num_units_har),
                    nn.ReLU(),
                    nn.Linear(num_units_har, har_output_shape)
                    # nn.Softmax(dim=-1)
                )

        def forward(self, x):
            x = self.core_model(x)
            if self.use_stacked_transform_heads:
                task_outputs = self.task_heads(x)
            else:
                task_outputs = {task: head(x) for task, head in self.task_heads.items()}
            if self.with_har_head:
                x = self.har_head(x)
                # x = x.permute(0, 2, 1)
                if x.dim() == 3:  # If input is (window_size, num_channels), add batch dim
                    # x = x.squeeze(2)
                    x = x.squeeze(1)

                task_outputs["har"] = x

            return task_outputs

    # Initialize the model
    full_model = MultitaskTransformHead(core_model, output_tasks, with_har_head, har_output_shape, num_units_har,
                                        input_shape)

    # Define optimizer
    # optimizer_instance = optimizer(full_model.parameters(), lr=learning_rate)
    optimizer_instance = optimizer

    # Define loss functions
    loss_fn = {
        task: nn.BCELoss() for task in output_tasks
    }
    if with_har_head:
        loss_fn["har"] = nn.CrossEntropyLoss()

    # Define metrics using torchmetrics
    metrics = {
        task: {
            "accuracy": BinaryAccuracy(),
            "auc": BinaryAUROC()
        } for task in output_tasks
    }
    if with_har_head:
        metrics["har"] = {
            "categorical_accuracy": MulticlassAccuracy(num_classes=har_output_shape),
            "precision": MulticlassPrecision(num_classes=har_output_shape, average="macro"),
            "recall": MulticlassRecall(num_classes=har_output_shape, average="macro"),
            "auc": MulticlassAUROC(num_classes=har_output_shape)
        }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_model = full_model.to(device)
    # Compile the model
    trainable_model = {
        "model": full_model,
        "optimizer": optimizer_instance,
        "loss_fn": loss_fn,
        "metrics": metrics
    }

    return trainable_model
