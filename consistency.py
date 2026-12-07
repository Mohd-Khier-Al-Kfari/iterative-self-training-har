import os
import numpy as np
import self_har_utilities
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from torchtnt.framework.callback import Callback
from torchtnt.framework.state import State
from torchtnt.framework.unit import TPredictUnit
import torch

__author__ = "Moh'd Khier Al Kfari"
__copyright__ = "Copyright (C) 2024 Moh'd Khier Al Kfari"

"""
Complementing the work of Al Kfari, Moh'D. Khier, and Lüdtke, Stefan: Domain Adaptation in Human Activity Recognition through Self-Training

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

#def Consistency(working_directory, file_path, dataset, ):

# Define a custom callback to save predictions at each epoch
class PredictionCallback(Callback):
    def __init__(self, dataset, file_path, device='cuda'):
        """
        Initialize PredictionCallback object.

        Args:
            dataset (dict): A dictionary containing dataset splits.
            file_path (str): Path to save prediction files.
            device (str): Device to run predictions on ('cuda' or 'cpu').
        """
        self.dataset = dataset
        self.file_path = file_path
        self.device = device
        os.makedirs(file_path, exist_ok=True)

    def on_predict_end(self, state: State, unit: TPredictUnit) -> None:
        """
        Hook called at the end of prediction.

        Args:
            state (State): The current state of the execution.
            unit (TPredictUnit): The prediction unit executing the predictions.
        """
        unit.model.eval()  # Ensure model is in evaluation mode
        with torch.no_grad():
            for data_type in self.dataset:
                if self.dataset[data_type] is None:
                    continue

                # Create directory for the current dataset type
                predictions_file_path = os.path.join(self.file_path, data_type)
                os.makedirs(predictions_file_path, exist_ok=True)

                # Get data and move it to the specified device
                if data_type == 'unlabelled_set':
                    data = self.dataset[data_type]['train'][0].to(self.device)
                else:
                    data = self.dataset[data_type][0].to(self.device)

                # Generate predictions
                predictions = unit.model(data)

                # If "Pre_Train" is in the path, extract the 8th element of predictions (classes)
                if "Pre_Train" in predictions_file_path:
                    predictions = predictions[:, 8]

                # Save predictions to a text file
                np.savetxt(f"{predictions_file_path}/pred_epoch{state.progress.epoch}.txt", predictions.cpu().numpy())

def compute_consistency(working_directory=""):
    """
    Compute consistency scores for predictions saved in specified directory.

    Args:
        working_directory (str): Path to the directory containing prediction files.

    Returns:
        None.
    """

    predictions_directory = working_directory
    folder_list = os.listdir(predictions_directory)

    for folder in folder_list:

        # Navigate to the current folder containing predictions
        predictions_directory = working_directory
        predictions_directory = os.path.join(predictions_directory, folder)
        file_list = os.listdir(predictions_directory)

        num_epochs = len(file_list)

        # Load predictions from the first epoch to determine the number of samples
        file = os.path.join(predictions_directory, file_list[0])
        predictions = np.loadtxt(file)
        num_samples = len(predictions)

        # Initialize arrays to store consistency scores and consistent predictions
        consistency_scores = np.zeros(num_samples)
        consistent_predictions = np.zeros(num_samples)
        consistent_predictions[:] = np.nan

        # Initialize consistency count for the current sample
        consistency_count = 0
        prev_predictions = None

        # Iterate through each sample in the dataset
        for epoch in range(num_epochs):
            # Read predictions for the current epoch
            file_path = os.path.join(predictions_directory, f"pred_epoch{epoch}.txt")
            current_predictions = np.loadtxt(file_path)
            current_p = np.argmax(current_predictions, axis=1)

            # Check consistency with previous predictions
            if prev_predictions is not None:
                equal = prev_p == current_p
                consistency_scores[equal] += 1
                if np.sum(consistency_scores >= 1):
                    #consistent_predictions[consistency_scores >= num_epochs/2] = current_p[consistency_scores >= num_epochs/2]
                    consistent_predictions[consistency_scores >= 1] = current_p[consistency_scores >= 1]

            # Update previous predictions for the next epoch
            prev_predictions = current_predictions
            prev_p = np.argmax(prev_predictions, axis=1)

        # Calculate consistency score for each sample
        consistency_scores = consistency_scores / (num_epochs - 1)

        # Create directory to save consistent predictions and scores
        consistent_predictions_and_scores_file_path = os.path.join(predictions_directory,
                                                                   "consistent_predictions_and_scores")

        os.makedirs(consistent_predictions_and_scores_file_path, exist_ok=True)


        # Save consistency scores and consistent predictions
        np.savetxt(f"{consistent_predictions_and_scores_file_path}\\consistency_scores.txt", consistency_scores)
        np.savetxt(f"{consistent_predictions_and_scores_file_path}\\consistent_predictions.txt", consistent_predictions)

        # Compute average consistency across all samples
        average_consistency = np.mean(consistency_scores)

def consistency_and_probability_selection(pred, label, data, consistency_scores=None, consistent_predictions=None,
                                          cons_th_upper=0.9, cons_th_lower=0.9, pred_th_upper=1, pred_th_lower=0.9,
                                          kind="consistency", boundary=False):
    """
    Select samples based on consistency scores, prediction probabilities, or combined.

    Args:
        pred (numpy.ndarray): Model predictions.
        label (numpy.ndarray): Ground truth labels.
        data (numpy.ndarray): Data samples.
        consistency_scores (str): Path to consistency scores file.
        consistent_predictions (str): Path to consistent predictions file.
        cons_th_upper (float): Upper threshold for consistency.
        cons_th_lower (float): Lower threshold for consistency.
        pred_th_upper (float): Upper threshold for prediction probability.
        pred_th_lower (float): Lower threshold for prediction probability.
        kind (str): Selection method ("consistency", "probability", or "combined").
        boundary (bool): Whether to include boundary cases.

    Returns:
        numpy.ndarray: Selected data samples.
        numpy.ndarray: Corresponding labels.
        numpy.ndarray: Corresponding pseudo-labels.
    """

    if kind == "probability":

        # Select samples based on prediction probability threshold
        print(f"Model performance where probability threshold is: {pred_th_lower}")
        if boundary:
            #cond = [np.sum((pred_th_upper >= pred) & (pred > pred_th_lower), axis=1) == 1]
            cond = [(pred_th_upper >= np.max(pred, axis=1)) & (np.max(pred, axis=1) > pred_th_lower)]
        else:
            #cond = [np.sum(pred >= pred_th_lower, axis=1) == 1]
            cond = [np.max(pred, axis=1) >= pred_th_lower]

        pseudo_label = pred[cond[0]]
        label = label[cond[0]]

        is_one_hot = True

    elif kind == "consistency":

        # Select samples based on consistency threshold
        print(f"Model performance where consistency threshold is: {cons_th_lower}")
        consistency_scores = np.loadtxt(consistency_scores)
        consistent_predictions = np.loadtxt(consistent_predictions)

        if boundary:
            cond = [(cons_th_upper >= consistency_scores) & (consistency_scores > cons_th_lower)]
        else:
            cond = [consistency_scores >= cons_th_lower]

        pseudo_label = consistent_predictions[cond[0]]
        label = np.argmax(label[cond[0]], axis=1)

        is_one_hot = False

    elif kind == "combined":

        # Select samples based on both consistency and probability thresholds
        print(f"Model performance where consistency threshold is: {cons_th_lower} and  probability threshold is: {pred_th_lower}")
        consistency_scores = np.loadtxt(consistency_scores)
        consistent_predictions = np.loadtxt(consistent_predictions)

        if boundary:
            cond = [(cons_th_upper >= consistency_scores) & (consistency_scores > cons_th_lower)] and \
                   [(pred_th_upper >= np.max(pred, axis=1)) & (np.max(pred, axis=1) > pred_th_lower)]
        else:
            cond = [consistency_scores >= cons_th_lower] and [np.max(pred, axis=1) >= pred_th_lower]

        pseudo_label = consistent_predictions[cond[0]]
        label = np.argmax(label[cond[0]], axis=1)

        is_one_hot = False

    else:
        return

    # Evaluate model performance
    print(self_har_utilities.evaluate_model_simple(pseudo_label, label, is_one_hot=is_one_hot))

    # Filter data based on selected samples
    data = data[cond[0]]

    return data, label, pseudo_label

def model_calibration(pred, label, data, consistency_scores=None, consistent_predictions=None, cons_th_upper=0.9,
                      cons_th_lower=0.9, pred_th_upper=1, pred_th_lower=0.9, kind="consistency", boundary=False):
    """
    Perform model calibration by evaluating F1 scores for different thresholds.

    Args:
        pred (numpy.ndarray): Model predictions.
        label (numpy.ndarray): Ground truth labels.
        data (numpy.ndarray): Data samples.
        consistency_scores (str): Path to consistency scores file.
        consistent_predictions (str): Path to consistent predictions file.
        cons_th_upper (float): Upper threshold for consistency.
        cons_th_lower (float): Lower threshold for consistency.
        pred_th_upper (float): Upper threshold for prediction probability.
        pred_th_lower (float): Lower threshold for prediction probability.
        kind (str): Selection method ("consistency", "probability", or "combined").
        boundary (bool): Whether to include boundary cases.

    Returns:
        None
    """

    thresholds = np.arange(0, 1.1, 0.1)

    # Calculate F1 scores for different thresholds
    f1_scores = []
    for i in range(1, len(thresholds)):
        selected_data, selected_label, selected_pseudo_label = \
            consistency_and_probability_selection(pred=pred, label=label, data=data,
                                                  consistency_scores=consistency_scores,
                                                  consistent_predictions=consistent_predictions,
                                                  cons_th_lower=thresholds[i-1], cons_th_upper=thresholds[i],
                                                  pred_th_lower=thresholds[i-1], pred_th_upper=thresholds[i],
                                                  kind=kind, boundary=True)

        if kind == "probability":
            selected_label = np.argmax(selected_label, axis=1)
            selected_pseudo_label = np.argmax(selected_pseudo_label, axis=1)

        f1 = f1_score(selected_label, selected_pseudo_label, average='weighted')
        f1_scores.append(f1)

    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.bar(thresholds[:-1], f1_scores, width=0.05, color='blue')
    plt.xlim(0, 1)
    plt.xlabel(f'{kind} Threshold')
    plt.ylabel('F1 Weighted Score')
    plt.title('Model Calibration')
    plt.grid(True)
    plt.show()

def evaluation_using_consistency(working_directory, tag, experiment_type, best_har_model, prepared_datasets,
                                 pred_th=0.9, cons_th=0.9):
    """
    Perform evaluation using consistency-based selection criteria.

    Args:
        working_directory (str): Path to the working directory.
        tag (str): Experiment tag.
        experiment_type (str): Type of experiment.
        best_har_model (torch.nn.Module): Trained model for Human Activity Recognition.
        prepared_datasets (dict): Prepared datasets for evaluation.
        pred_th (float): Prediction probability threshold.
        cons_th (float): Consistency threshold.

    Returns:
        None
    """

    def get_predictions(model, data):
        model.eval()
        with torch.no_grad():
            predictions = model(data)
            probabilities = torch.softmax(predictions, dim=-1)
        return probabilities

    # Evaluate on labelled test set
    data = prepared_datasets['labelled']['test'][0]
    label = prepared_datasets['labelled']['test'][1]
    pred = get_predictions(best_har_model, data)

    selected_data, selected_label, selected_pseudo_label = \
        consistency_and_probability_selection(pred=pred, label=label, data=data, pred_th_lower=pred_th,
                                              kind="probability")

    model_calibration(pred=pred, label=label, data=data, pred_th_lower=pred_th, kind="probability")

    # Evaluate on labelled test set with consistency scores
    consistency_scores = fr"{working_directory}/pred/{tag}/{experiment_type}/test_set/consistent_predictions_and_scores/consistency_scores.txt"
    consistent_predictions = fr"{working_directory}/pred/{tag}/{experiment_type}/test_set/consistent_predictions_and_scores/consistent_predictions.txt"

    selected_data, selected_label, selected_pseudo_label = \
        consistency_and_probability_selection(pred=pred, label=label, data=data, consistency_scores=consistency_scores,
                                              consistent_predictions=consistent_predictions,
                                              cons_th_lower=cons_th, kind="consistency")

    model_calibration(pred=pred, label=label, data=data, consistency_scores=consistency_scores,
                      consistent_predictions=consistent_predictions, cons_th_lower=cons_th, kind="consistency")

    # Evaluate on unlabelled training set
    data_unlabelled = prepared_datasets['unlabelled']['train'][0]
    label_unlabelled = prepared_datasets['unlabelled']['train'][1]
    pred_unlabelled = get_predictions(best_har_model, data_unlabelled)

    selected_data, selected_label, selected_pseudo_label = \
        consistency_and_probability_selection(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled,
                                              pred_th_lower=pred_th, kind="probability")

    model_calibration(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled, pred_th_lower=pred_th,
                      kind="probability")

    # Evaluate on unlabelled training set with consistency scores
    consistency_scores = fr"{working_directory}/pred/{tag}/{experiment_type}/unlabelled_set/consistent_predictions_and_scores/consistency_scores.txt"
    consistent_predictions = fr"{working_directory}/pred/{tag}/{experiment_type}/unlabelled_set/consistent_predictions_and_scores/consistent_predictions.txt"

    selected_data, selected_label, selected_pseudo_label = \
        consistency_and_probability_selection(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled,
                                              consistency_scores=consistency_scores,
                                              consistent_predictions=consistent_predictions,
                                              cons_th_lower=cons_th, kind="consistency")

    model_calibration(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled,
                      consistency_scores=consistency_scores, consistent_predictions=consistent_predictions,
                      cons_th_lower=cons_th, kind="consistency")

    print("consistency")
