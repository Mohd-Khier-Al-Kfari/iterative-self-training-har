import os
import numpy as np

import self_har_trainers
import self_har_utilities
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
import re
from torchtnt.framework.callback import Callback
from torchtnt.framework.state import State
from torchtnt.framework.unit import TPredictUnit
import torch
from self_har_utilities import data_loader
from torch.utils.data import DataLoader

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

    def predict_on_end(self, state: State, model: TPredictUnit, epoch, batch_size) -> None:
        """
        Ensures self.dataset[data_type] is a PyTorch DataLoader,
        then iterates through the data to generate predictions.

        Args:
            state (State): The current state of execution.
            model (TPredictUnit): The prediction unit executing the predictions.
        """
        model.eval()  # Set model to evaluation mode

        # Ensure self.dataset[data_type] is a DataLoader
        for data_type in self.dataset:
            predictions = self_har_trainers.torch_model_predict(model, self.dataset[data_type], batch_size,
                                                                shuffle=False, data_type=data_type)

            # Create directory for the current dataset type
            predictions_file_path = os.path.join(self.file_path, data_type)
            os.makedirs(predictions_file_path, exist_ok=True)

            # Save predictions
            if isinstance(predictions, dict):  # Multi-task learning (outputs as dictionary)
                np.savetxt(f"{predictions_file_path}/pred_epoch{epoch}.txt", predictions['har'].squeeze(axis=1), fmt="%.6f")
            else:
                np.savetxt(f"{predictions_file_path}/pred_epoch{epoch}.txt", predictions, fmt="%.6f")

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
        txt_files = list(filter(lambda f: f.endswith('.txt'), file_list))
        txt_files = sorted(txt_files, key=lambda x: int(re.search(r'\d+', x).group()))

        num_epochs = len(txt_files)

        # Load predictions from the first epoch to determine the number of samples
        file = os.path.join(predictions_directory, txt_files[0])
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
                                                                   "consistency")
                                                                   #"consistent_predictions_and_scores")

        os.makedirs(consistent_predictions_and_scores_file_path, exist_ok=True)


        # Save consistency scores and consistent predictions
        np.savetxt(f"{consistent_predictions_and_scores_file_path}/scores.txt", consistency_scores)
        np.savetxt(f"{consistent_predictions_and_scores_file_path}/predictions.txt", consistent_predictions)

        # Compute average consistency across all samples
        average_consistency = np.mean(consistency_scores)


def consistency_and_probability_selection(pred, label, data, consistency_scores=None, consistent_predictions=None,
                                          cons_th_upper=1, cons_th_lower=0.9, pred_th_upper=1, pred_th_lower=0.9,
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

        #pseudo_label = consistent_predictions[cond[0]]
        #label = np.argmax(label[cond[0]], axis=1)
        pseudo_label = pred[cond[0]]
        label = label[cond[0]]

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
    #print(self_har_utilities.evaluate_model_simple(pseudo_label, label, is_one_hot=is_one_hot))

    # Filter data based on selected samples
    data = data[cond[0]]

    # Find the label with the highest probability for each index in indices_true
    indices_true = np.where(cond[0])[0]

    return data, pseudo_label, label, indices_true

def model_calibration (pred, label, data, consistency_scores=None, consistent_predictions=None, cons_th_upper=0.9,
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
        best_har_model (keras.Model): Trained model for Human Activity Recognition.
        prepared_datasets (dict): Prepared datasets for evaluation.
        pred_th (float): Prediction probability threshold.
        cons_th (float): Consistency threshold.

    Returns:
        None
    """

    # Evaluate on labelled test set
    data = prepared_datasets['labelled']['test'][0]
    pred = best_har_model.predict(data)
    label = prepared_datasets['labelled']['test'][1]
    selected_data, selected_label, selected_pseudo_label =\
        consistency_and_probability_selection(pred=pred, label=label, data=data, pred_th_lower=pred_th,
                                              kind="probability")

    model_calibration(pred=pred, label=label, data=data, pred_th_lower=pred_th, kind="probability")

    # Evaluate on labelled test set with consistency scores
    consistency_scores = fr"{working_directory}\pred\{tag}\{experiment_type}\test_set\consistency\scores.txt"
    consistent_predictions = fr"{working_directory}\pred\{tag}\{experiment_type}\test_set\consistency\predictions.txt"
    selected_data, selected_label, selected_pseudo_label = \
        consistency_and_probability_selection(pred=pred, label=label, data=data, consistency_scores=consistency_scores,
                                              consistent_predictions=consistent_predictions,
                                              cons_th_lower=cons_th, kind="consistency")
    model_calibration(pred=pred, label=label, data=data, consistency_scores=consistency_scores,
                      consistent_predictions=consistent_predictions, cons_th_lower=cons_th, kind="consistency")

    # Evaluate on unlabelled training set
    data_unlabelled = prepared_datasets['unlabelled']['train'][0]
    pred_unlabelled = best_har_model.predict(data_unlabelled)
    label_unlabelled = prepared_datasets['unlabelled']['train'][1]
    selected_data, selected_label, selected_pseudo_label = \
        consistency_and_probability_selection(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled,
                                              pred_th_lower=pred_th, kind="probability")

    model_calibration(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled, pred_th_lower=pred_th,
                      kind="probability")

    # Evaluate on unlabelled training set with consistency scores
    consistency_scores = fr"{working_directory}\pred\{tag}\{experiment_type}\unlabelled_set\consistency\scores.txt"
    consistent_predictions = fr"{working_directory}\pred\{tag}\{experiment_type}\unlabelled_set\consistency\predictions.txt"
    selected_data, selected_label, selected_pseudo_label = \
        consistency_and_probability_selection(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled,
                                              consistency_scores=consistency_scores,
                                              consistent_predictions=consistent_predictions,
                                              cons_th_lower=cons_th, kind="consistency")

    model_calibration(pred=pred_unlabelled, label=label_unlabelled, data=data_unlabelled,
                      consistency_scores=consistency_scores, consistent_predictions=consistent_predictions,
                      cons_th_lower=cons_th, kind="consistency")

    print("consistency")

# Define a function to filter predictions based on surrounding predictions within a window (consistency over time)
def filter_predictions_using_consistency_over_time(y_pred, y_true, window_size):
    """
     Filter predictions using consistency over time.

     Args:
     - y_pred (numpy.ndarray): Array of predicted labels.
     - y_true (numpy.ndarray): Array of true labels.
     - window_size (int): Size of the window to consider.

     Returns:
     - filtered_y_pred (numpy.ndarray): Filtered array of predicted labels.
     - filtered_y_true (numpy.ndarray): Filtered array of true labels.
     - indices_of_good_samples (numpy.ndarray): Indices of good samples in filtered_y_pred.
     - indices_of_bad_samples (numpy.ndarray): Indices of bad samples in filtered_y_pred.
     """
    # Initialize an empty list to store filtered predictions
    filtered_y_pred = []
    y_pred = np.argmax(y_pred, axis=1)
    y_true = np.argmax(y_true, axis=1)

    # Iterate over each prediction in the input list
    for i in range(len(y_pred)):
        # Get the surrounding predictions within the specified window
        start_index = max(0, i - window_size)
        end_index = min(len(y_pred), i + window_size + 1)
        window = y_pred[start_index:end_index]

        # Check if the current prediction matches the last and next two predictions
        current_prediction = y_pred[i]
        if all(pred == current_prediction for pred in window):
            filtered_y_pred.append(current_prediction)  # Append current prediction if it matches
        else:
            filtered_y_pred.append(np.nan)  # Replace unmatched predictions with None

    # Convert list to numpy array
    filtered_y_pred = np.array(filtered_y_pred)

    # Get indices where filtered_predictions_array is or is not np.nan
    indices_of_bad_samples = np.where(np.isnan(filtered_y_pred))[0]
    indices_of_good_samples = np.where(~np.isnan(filtered_y_pred))[0]

    # Drop NaN values from filtered_predictions and ture
    filtered_y_pred = filtered_y_pred[indices_of_good_samples]
    filtered_y_true = y_true[indices_of_good_samples]

    return filtered_y_pred, filtered_y_true, indices_of_good_samples, indices_of_bad_samples


def select_samples(y_pred, y_true, dataset, steps=200, num_activity=4, num_samples_per_class=1000, plot=False):
    """
     Select samples based on prediction consistency over time.

     Args:
     - y_pred (numpy.ndarray): Array of predicted labels.
     - y_true (numpy.ndarray): Array of true labels.
     - dataset (numpy.ndarray): Input dataset.
     - steps (int): Number of steps for the selection process.
     - num_activity (int): Number of activity classes.
     - num_samples_per_class (int): Number of samples per class.
     - plot (bool): Whether to plot the results.

    Returns:
    if plot is True:
        - selected_good_samples_per_class_dic (dict): Dictionary containing all the selected good samples per class over all steps.
        - selected_bad_samples_per_class_dic (dict): Dictionary containing all selected bad samples per class over all steps.
    else:
        - filtered_dataset (dict): Dictionary containing filtered dataset samples.
        - selected_good_samples_per_class (dict): Dictionary containing selected good samples per class.
        - selected_bad_samples_per_class (dict): Dictionary containing selected bad samples per class.
     """

    # Initialize dictionaries to store selected samples
    number_of_good_samples_per_class = {class_label: np.inf for class_label in range(num_activity)}
    selected_good_samples_per_class = {class_label: np.nan for class_label in range(num_activity)}
    number_of_bad_samples_per_class = {class_label: np.inf for class_label in range(num_activity)}
    selected_bad_samples_per_class = {class_label: np.nan for class_label in range(num_activity)}

    # Initialize dictionaries to store samples for each step
    selected_good_samples_per_class_dic = {}
    selected_bad_samples_per_class_dic = {}

    # Iterate over each step
    for step in range(steps):
        stop = True

        # Filter predictions using consistency over time
        filtered_y_pred, filtered_y_true, indices_of_good_samples, indices_of_bad_samples = (
            filter_predictions_using_consistency_over_time(y_pred, y_true, window_size=step))

        # Iterate over the unique items and their counts
        for item, count in zip(*np.unique(filtered_y_pred, return_counts=True)):
            # Select samples based on the closest difference and their counts
            if (abs(count - num_samples_per_class) < abs(
                    number_of_good_samples_per_class[item] - num_samples_per_class)) or plot:
                number_of_good_samples_per_class[item] = count
                selected_good_samples_per_class[item] = indices_of_good_samples[np.argmax(y_pred[indices_of_good_samples], axis=1) == item]
                stop = False

        # Iterate over unique items and their counts
        for item, count in zip(*np.unique(np.argmax(y_pred[indices_of_bad_samples], axis=1), return_counts=True)):
            # Select samples based on the closest difference
            if ((abs(count - num_samples_per_class) < abs(number_of_bad_samples_per_class[item]- num_samples_per_class))
                    or plot):
                number_of_bad_samples_per_class[item] = count
                selected_bad_samples_per_class[item] = indices_of_bad_samples[np.argmax(y_pred[indices_of_bad_samples], axis=1) == item]
                stop = False

        for item in range(num_activity):
            if number_of_good_samples_per_class[item]==np.inf:
                number_of_good_samples_per_class[item] = 0
                selected_good_samples_per_class[item] = []

            if number_of_bad_samples_per_class[item] == np.inf:
                number_of_bad_samples_per_class[item] = 0
                selected_bad_samples_per_class[item] = []

        if plot :
            # Store the values in a new dictionary for this iteration
            selected_good_samples_per_class_dic[step] = \
                {class_label: number_of_good_samples_per_class[class_label] for class_label in range(num_activity)}, \
                    {class_label: selected_good_samples_per_class[class_label] for class_label in range(num_activity)}

            selected_bad_samples_per_class_dic[step] = \
                {class_label: number_of_bad_samples_per_class[class_label] for class_label in range(num_activity)}, \
                    {class_label: selected_bad_samples_per_class[class_label] for class_label in range(num_activity)}
            if (len(y_pred) == sum(number_of_bad_samples_per_class.values())
                    and max(number_of_good_samples_per_class.values()) <= 5):
                stop = True

        #if stop and not plot:
        if stop:
            break

    if plot:
        return selected_good_samples_per_class_dic, selected_bad_samples_per_class_dic

    else:
        # Create filtered dataset using selected samples
        data = []
        pseudo_label = []
        label = []
        filtered_dataset = {class_label: np.nan for class_label in range(num_activity)}
        for item in range(num_activity):
            if np.sum(np.isnan(selected_good_samples_per_class[item])) == 0:
                filtered_dataset[item] = ({"data": dataset[selected_good_samples_per_class[item], :],
                                           "y_true": y_true[selected_good_samples_per_class[item], :],
                                           "y_pred": y_pred[selected_good_samples_per_class[item], :]})
                data.append(dataset[selected_good_samples_per_class[item], :])
                label.append(y_true[selected_good_samples_per_class[item], :])
                pseudo_label.append(y_pred[selected_good_samples_per_class[item], :])
            else:
                filtered_dataset[item] = ({"data": [],
                                           "y_true": [],
                                           "y_pred": []})
                data.append([])
                label.append([])
                pseudo_label.append([])

        data = np.concatenate(data, axis=0)
        label = np.concatenate(label, axis=0)
        pseudo_label = np.concatenate(pseudo_label, axis=0)

        #return filtered_dataset, selected_good_samples_per_class, selected_bad_samples_per_class
        return data, pseudo_label, label, np.concatenate(list(selected_good_samples_per_class.values()))


"""# Iterate over the unique items and their counts
for item in range(num_activity):
    _, count = np.unique(filtered_y_pred, return_counts=True)
    # Select samples based on the closest difference and their counts
    if (abs(count - num_samples_per_class) < abs(
            number_of_good_samples_per_class[item] - num_samples_per_class)) or plot:
        number_of_good_samples_per_class[item] = count
        selected_good_samples_per_class[item] = indices_of_good_samples[
            np.argmax(y_pred[indices_of_good_samples], axis=1) == item]
        stop = False

    if number_of_good_samples_per_class[item] == np.inf:
        number_of_good_samples_per_class[item] = 0
        selected_good_samples_per_class[item] = []

    _, count = np.unique(np.argmax(y_pred[indices_of_bad_samples], axis=1), return_counts=True)
    # Select samples based on the closest difference
    if ((abs(count - num_samples_per_class) < abs(number_of_bad_samples_per_class[item] - num_samples_per_class))
            or plot):
        number_of_bad_samples_per_class[item] = count
        selected_bad_samples_per_class[item] = indices_of_bad_samples[
            np.argmax(y_pred[indices_of_bad_samples], axis=1) == item]
        stop = False

    if number_of_bad_samples_per_class[item] == np.inf:
        number_of_bad_samples_per_class[item] = 0
        selected_bad_samples_per_class[item] = []
"""