import os
import numpy as np
import self_har_trainers
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
import re
import json
import glob
import time
from scipy.stats import norm
from self_har_utilities import (data_loader, get_config_default_value_if_none, generate_unlabelled_datasets_variations,
                                to_one_hot, initialize_and_load_model)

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

        # Keep only .npy prediction files (your current format)
        npy_files = [f for f in file_list if f.endswith(".npy")]

        # Sort by epoch number (handles pred_epoch2.npy vs pred_epoch10.npy correctly)
        npy_files = sorted(npy_files, key=lambda x: int(re.search(r"epoch(\d+)", x).group(1)))

        num_epochs = len(npy_files)

        # Load predictions from the first epoch to determine the number of samples
        file0 = os.path.join(predictions_directory, npy_files[0])
        predictions = np.load(file0, allow_pickle=False)

        num_samples = predictions.shape[0]  # predictions is typically (N, C)
        """
        txt_files = list(filter(lambda f: f.endswith('.txt'), file_list))
        txt_files = sorted(txt_files, key=lambda x: int(re.search(r'\d+', x).group()))

        num_epochs = len(txt_files)

        # Load predictions from the first epoch to determine the number of samples
        file = os.path.join(predictions_directory, txt_files[0])
        predictions = np.loadtxt(file)
        num_samples = len(predictions)
        """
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
            # file_path = os.path.join(predictions_directory, f"pred_epoch{epoch}.txt")
            # current_predictions = np.loadtxt(file_path)
            file_path = os.path.join(predictions_directory, f"pred_epoch{epoch}.npy")
            current_predictions = np.load(file_path, allow_pickle=False)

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
        consistent_predictions_and_scores_file_path = os.path.join(predictions_directory, "consistency")
                                                                   #"consistent_predictions_and_scores")

        os.makedirs(consistent_predictions_and_scores_file_path, exist_ok=True)


        # Save consistency scores and consistent predictions
        np.save(f"{consistent_predictions_and_scores_file_path}/scores.npy",
                np.asarray(consistency_scores, dtype=np.float32))
        np.save(f"{consistent_predictions_and_scores_file_path}/predictions.npy",
                np.asarray(consistent_predictions, dtype=np.float32))
        # np.savetxt(f"{consistent_predictions_and_scores_file_path}/scores.txt", consistency_scores)
        # np.savetxt(f"{consistent_predictions_and_scores_file_path}/predictions.txt", consistent_predictions)

        # Compute average consistency across all samples
        average_consistency = np.mean(consistency_scores)

def consistency_and_probability_selection(pred, label, data, consistency_scores=None, consistent_predictions=None,
                                          cons_th_upper=1, cons_th_lower=0.9, pred_th_upper=1, pred_th_lower=0.9,
                                          kind="consistency", boundary=False, data_type="soruce", prepared_datasets=''):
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
        # consistency_scores = np.loadtxt(consistency_scores)
        # consistent_predictions = np.loadtxt(consistent_predictions)
        consistency_scores = np.load(consistency_scores, allow_pickle=False)
        consistent_predictions = np.load(consistent_predictions, allow_pickle=False)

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
        # consistency_scores = np.loadtxt(consistency_scores)
        # consistent_predictions = np.loadtxt(consistent_predictions)
        consistency_scores = np.load(consistency_scores, allow_pickle=False)
        consistent_predictions = np.load(consistent_predictions, allow_pickle=False)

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
    # Convert the Prob. to one hot value
    pseudo_label = to_one_hot(pseudo_label)
    return combine_datasets_with_flag(data, pseudo_label, prepared_datasets, data_type, use_flag=True)

    """
    if "source" in data_type and "target" in data_type:
        data = np.concatenate([data, prepared_datasets['labelled']["train"][0]])
        pseudo_label = np.concatenate([pseudo_label, prepared_datasets['labelled']["train"][1]])

    elif "target" in data_type:
        data = prepared_datasets['labelled']["train"][0]
        pseudo_label = prepared_datasets['labelled']["train"][1]

    elif "source" in data_type:
        data = data
        pseudo_label = pseudo_label

    return data, pseudo_label, label, indices_true
"""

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
    consistency_scores = fr"{working_directory}\pred\{tag}\{experiment_type}\test_set\consistency\scores.npy"
    consistent_predictions = fr"{working_directory}\pred\{tag}\{experiment_type}\test_set\consistency\predictions.npy"
    # consistency_scores = fr"{working_directory}\pred\{tag}\{experiment_type}\test_set\consistency\scores.txt"
    # consistent_predictions = fr"{working_directory}\pred\{tag}\{experiment_type}\test_set\consistency\predictions.txt"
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
    consistency_scores = fr"{working_directory}\pred\{tag}\{experiment_type}\unlabelled_set\consistency\scores.npy"
    consistent_predictions = fr"{working_directory}\pred\{tag}\{experiment_type}\unlabelled_set\consistency\predictions.npy"
    # consistency_scores = fr"{working_directory}\pred\{tag}\{experiment_type}\unlabelled_set\consistency\scores.txt"
    # consistent_predictions = fr"{working_directory}\pred\{tag}\{experiment_type}\unlabelled_set\consistency\predictions.txt"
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

def select_samples(y_pred, y_true, dataset, steps=200, num_activity=4, num_samples_per_class=1000, plot=False,
                   data_type="soruce", prepared_datasets="", data_percentage=0.25, percentage=False):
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

    if percentage:
        num_samples_per_class = max(1, int((len(y_pred) / num_activity) * data_percentage))  # Ensure at least one sample is selected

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
        pseudo_label = to_one_hot(pseudo_label)
        return combine_datasets_with_flag(data, pseudo_label, prepared_datasets, data_type, use_flag=True)

        """
        if "source" in data_type and "target" in data_type:
            data = np.concatenate([data, prepared_datasets['labelled']["train"][0]])
            pseudo_label = np.concatenate([pseudo_label, prepared_datasets['labelled']["train"][1]])

        elif "source" in data_type:
            data = prepared_datasets['labelled']["train"][0]
            pseudo_label = prepared_datasets['labelled']["train"][1]

        elif "target" in data_type:
            data = data
            pseudo_label = pseudo_label

        #return filtered_dataset, selected_good_samples_per_class, selected_bad_samples_per_class
        return data, pseudo_label, label, np.concatenate(list(selected_good_samples_per_class.values()))
    """

def load_selected_data(working_directory: str,previous_config: dict, prepared_datasets: dict, data_type: str,
                       experiment_config: dict, selection_methods_dir = 'consistency over time'):
    """
    Load selected consistent samples based on percentage match from stored JSON results.

    Args:
        working_directory (str): Base working directory containing the results.
        previous_config (dict): Dictionary with configuration, must contain 'tag'.
        prepared_datasets (dict): Datasets with labelled source/target data.
        data_type (str): One of 'source', 'target', or 'source_target'.
        experiment_config (dict): Experiment config with 'data_percentage' to match.

    Returns:
        tuple: (data, pseudo_label, label, selected_good_indices_combined)
    """

    # Extract the target dataset name from the directory
    target_dataset = working_directory.split('target', 1)[-1].strip()

    # Build path to the specific JSON file
    json_path = os.path.join(
        working_directory,
        f"plots/{selection_methods_dir}",
        f"Target Dataset ({target_dataset})",
        f"{previous_config['tag']}.json"
    )

    # Load JSON data
    try:
        with open(json_path, 'r') as file:
            json_data = json.load(file)
        print(f"✅ Loaded data from: {json_path}")
    except Exception as e:
        print(f"❌ Failed to read file: {json_path}\nError: {e}")
        return 0

    # Extract list of percentage values and find the closest match
    data_percentage_list = [
        value['percentage']
        for key, value in json_data.items()
        if key != 'data' and 'percentage' in value
    ]
    percentage_array = np.asarray(data_percentage_list)
    idx = (np.abs(percentage_array - experiment_config['data_percentage'])).argmin()

    # Select the corresponding data based on position (excluding 'data')
    filtered_keys = [key for key in json_data if key != 'data']
    selected_key = filtered_keys[idx]
    selected_data = json_data[selected_key]
    full_data = json_data['data']

    # Extract selected samples and labels
    selected_good_samples = selected_data['selected_good_indices']
    selected_indices = selected_data['selected_good_indices']
    label = np.array(full_data['unfiltered_y_true'])[selected_indices]
    pseudo_label = to_one_hot(np.array(full_data['unfiltered_y_pred'])[selected_indices])
    data = np.array(full_data['unfiltered_data'])[selected_indices]
    return combine_datasets_with_flag(data, pseudo_label, prepared_datasets, data_type, use_flag=True)
    """
    # Apply data type-specific logic
    if "source" in data_type and "target" in data_type:
        data = np.concatenate([data, prepared_datasets['labelled']["train"][0]])
        pseudo_label = np.concatenate([pseudo_label, prepared_datasets['labelled']["train"][1]])
    elif "source" in data_type:
        data = prepared_datasets['labelled']["train"][0]
        pseudo_label = prepared_datasets['labelled']["train"][1]
    elif "target" in data_type:
        pass  # data and pseudo_label already defined

    return data, pseudo_label, label, selected_good_samples
    """

def create_pseudo_labels(selection_method, prepared_datasets, model, working_directory, previous_config,
                         experiment_config, batch_size, output_shape, consistency_filter_steps, labelled_repeat,
                         data_type="unlabelled", testing_consistency_evaluation=False, plot_testing_consistency=False):
    # Use the prediction function for model inference
    unlabelled_pred_prob = self_har_trainers.torch_model_predict(model, prepared_datasets['unlabelled']['train'],
                                                                 batch_size, shuffle=False)
    """
    labels = prepared_datasets['unlabelled']['train'][1]
    data = prepared_datasets['unlabelled']['train'][0]

    if selection_method == 'probability':

        np_self_labelled = consistency_and_probability_selection(
            pred=unlabelled_pred_prob,
            label=labels,
            data=data,
            pred_th_lower=get_config_default_value_if_none(experiment_config, 'self_training_minimum_confidence'),
            kind=selection_method,
            boundary=False,
            data_type=data_type,
            prepared_datasets=prepared_datasets
        )

    elif selection_method == 'consistency':
        np_self_labelled = list(consistency_and_probability_selection(
            pred=unlabelled_pred_prob,
            label=labels,
            data=data,
            consistency_scores=fr"{working_directory}/pred/{previous_config['tag']}/{previous_config['type']}/unlabelled_set/consistency/scores.txt",
            consistent_predictions=fr"{working_directory}/pred/{previous_config['tag']}/{previous_config['type']}/unlabelled_set/consistency/predictions.txt",
            cons_th_lower=get_config_default_value_if_none(experiment_config, 'self_training_minimum_confidence'),
            kind=selection_method,
            boundary=False,
            data_type=data_type,
            prepared_datasets=prepared_datasets
        ))

        np_self_labelled = tuple(np_self_labelled)

    elif selection_method == 'consistency over time':
        np_self_labelled = select_samples(
            y_pred=unlabelled_pred_prob,
            y_true=labels,
            dataset=data,
            steps=consistency_filter_steps,
            num_activity=len(prepared_datasets['labelled']['label_map']),
            num_samples_per_class=get_config_default_value_if_none(experiment_config, 'self_training_samples_per_class'),
            plot=False,
            data_type=data_type,
            prepared_datasets=prepared_datasets
        )
    """

    # select_top_k_samples_per_class(unlabelled_pred_prob, scores, k, selection_type)
    if selection_method == 'probability':
        np_self_labelled = load_selected_data(working_directory, previous_config, prepared_datasets, data_type,
                                              experiment_config, selection_methods_dir=
                                              f"number_of_samples_per_class_selected_based_on_{selection_method.lower()}")
        if np_self_labelled == 0:
            np_self_labelled = select_top_k_samples_per_class(unlabelled_pred_prob, unlabelled_pred_prob,
                                                              experiment_config['data_percentage'],
                                                              selection_method,
                                                              percentage=experiment_config['percentage'],
                                                              prepared_datasets=prepared_datasets,
                                                              data_type=experiment_config['data_type']
                                                              )
        # selected_preds = predictions[selected_indices]
        # selected_true = y_true_labels[selected_indices]

    elif selection_method == 'consistency':

        np_self_labelled = load_selected_data(working_directory, previous_config, prepared_datasets, data_type,
                                              experiment_config, selection_methods_dir=
                                              f"number_of_samples_per_class_selected_based_on_{selection_method.lower()}")
        if np_self_labelled == 0:
            file = fr"{working_directory}/pred/{previous_config['tag']}/{previous_config['type']}/unlabelled_set/consistency"
            # file = fr"{working_directory}/pred/{previous_config['tag']}/har_full_train/unlabelled_set/consistency"
            consistency_scores_path = fr"{file}/scores.npy"
            consistent_predictions_path = fr"{file}/predictions.npy"

            consistency_scores = np.load(consistency_scores_path, allow_pickle=False)
            consistent_predictions = np.load(consistent_predictions_path, allow_pickle=False)

            # consistency_scores = fr"{file}/scores.txt"
            # consistent_predictions = fr"{file}/predictions.txt"
            # consistency_scores = np.loadtxt(consistency_scores)
            # consistent_predictions = np.loadtxt(consistent_predictions)

            np_self_labelled = select_top_k_samples_per_class(unlabelled_pred_prob, unlabelled_pred_prob,
                                                              experiment_config['data_percentage'],
                                                              selection_method,
                                                              percentage=experiment_config['percentage'],
                                                              consistency_scores=consistency_scores,
                                                              consistent_predictions=consistent_predictions,
                                                              prepared_datasets=prepared_datasets,
                                                              data_type=experiment_config['data_type']
                                                              )

    elif selection_method == 'testing consistency':

        np_self_labelled = load_selected_data(working_directory, previous_config, prepared_datasets, data_type,
                                              experiment_config, selection_methods_dir=
                                              f"number_of_samples_per_class_selected_based_on_{selection_method.lower()}")
        if np_self_labelled == 0:
            unlabelled_pred, unlabelled_std= self_har_trainers.torch_model_predict(model,
                                                                         prepared_datasets['unlabelled']['train'],
                                                                         batch_size, shuffle=False,
                                                                         testing_consistency_evaluation=testing_consistency_evaluation)
            if plot_testing_consistency==True:
                return unlabelled_pred, unlabelled_std

            np_self_labelled = select_top_k_samples_per_class(unlabelled_pred, unlabelled_std,
                                                              experiment_config['data_percentage'],
                                                              selection_method,
                                                              percentage=experiment_config['percentage'],
                                                              prepared_datasets=prepared_datasets,
                                                              data_type=experiment_config['data_type']
                                                              )

    elif selection_method == 'consistency over time':
        np_self_labelled = load_selected_data(working_directory, previous_config, prepared_datasets, data_type,
                                              experiment_config, selection_methods_dir = 'consistency over time')
        if np_self_labelled==0:
            np_self_labelled = select_samples(
                y_pred=unlabelled_pred_prob,
                y_true=prepared_datasets['unlabelled']['train'][1],
                dataset=prepared_datasets['unlabelled']['train'][0],
                steps=consistency_filter_steps,
                num_activity=len(prepared_datasets['labelled']['label_map']),
                num_samples_per_class=get_config_default_value_if_none(experiment_config,
                                                                       'self_training_samples_per_class'),
                plot=False,
                data_type=data_type,
                prepared_datasets=prepared_datasets,
                data_percentage=experiment_config['data_percentage'],
                percentage=experiment_config['percentage']

            )

    else:
        # Create pseudo label for the unlabelled_combined data using the teacher model
        # unlabelled_pred_prob = prediction(prepared_datasets['unlabelled_combined'], previous_config, batch_size)
        unlabelled_pred_prob = self_har_trainers.torch_model_predict(model, prepared_datasets['unlabelled_combined'],
                                                                     batch_size, shuffle=False)

        np_self_labelled = pick_top_samples_per_class_np(
            prepared_datasets['unlabelled_combined'],
            unlabelled_pred_prob,
            num_samples_per_class=get_config_default_value_if_none(experiment_config, 'self_training_samples_per_class'),
            minimum_threshold=get_config_default_value_if_none(experiment_config, 'self_training_minimum_confidence'),
            plurality_only=get_config_default_value_if_none(experiment_config, 'self_training_plurality_only')
        )

    return np_self_labelled

def combine_selection_methods(
    selection_methods,
    prepared_datasets,
    model,
    working_directory,
    previous_config,
    experiment_config,
    batch_size,
    output_shape,
    consistency_filter_steps,
    labelled_repeat,
    data_type="unlabelled",
    testing_consistency_evaluation=False,
    plot_testing_consistency=False,
    mc_dropout_rate=0.5,
    mc_num_passes=100,
):
    """
    Collect per-sample scores/probabilities for multiple selection methods
    AND compute:
        - unweighted mean over methods
        - final combined std (between-method + within-method)

    For each method m, sample i, class k:
        s_{m,i,k} = scores[m][i, k]
        sigma_{m,i,k} = std[m][i, k] (0 for methods without std, e.g. probability)

    Combined mean (unweighted):
        mu_{i,k} = (1/M) * sum_m s_{m,i,k}

    Between-method variance (disagreement):
        Var_between(i,k) = (1/M) * sum_m (s_{m,i,k} - mu_{i,k})^2

    Within-method variance (average of per-method std^2):
        Var_within(i,k) = (1/M) * sum_m sigma_{m,i,k}^2

    Final combined std:
        tau_{i,k} = sqrt( Var_between(i,k) + Var_within(i,k) )

    Returns
    -------
    results : dict
        Per-method information:
            results[method_name] = {
                "scores": (N, C) array,
                "std":    (N, C) array or None
            }
    combined_mean : np.ndarray, shape (N, C)
        Unweighted mean over methods.
    combined_std : np.ndarray, shape (N, C)
        Final combined std (between + within).
    """

    # selection_methods can be a string or list
    if isinstance(selection_methods, str):
        selection_methods = [selection_methods]

    results = {}

    tag = previous_config.get("tag", "")
    exp_type = previous_config.get("type", "")

    # --------------------------------------------------------------- #
    # 1) Collect scores (+ std where available) for each method
    # --------------------------------------------------------------- #
    for method in selection_methods:
        method_key = method
        m = method.lower()

        # 1. probability / softmax
        if m in ("probability", "softmax"):
            unlabelled_pred_prob = self_har_trainers.torch_model_predict(
                model,
                prepared_datasets["unlabelled"]["train"],
                batch_size,
                shuffle=False,
            )

            scores = np.asarray(unlabelled_pred_prob, dtype=np.float32)
            # std is assumed 0 for this method
            results[method_key] = {
                "scores": scores,
            }

        # 2. testing_consistency
        elif m in ("testing_consistency", "test_consistency",
                   "testing consistency", "test consistency"):
            unlabelled_pred_prob, unlabelled_std, all_outputs_stochastic = self_har_trainers.torch_model_predict(
                model,
                prepared_datasets["unlabelled"]["train"],
                batch_size,
                shuffle=False,
                testing_consistency_evaluation=testing_consistency_evaluation,
                mc_dropout_rate=mc_dropout_rate,
                mc_num_passes=mc_num_passes,
            )

            scores = np.asarray(unlabelled_pred_prob, dtype=np.float32)
            std = np.asarray(unlabelled_std, dtype=np.float32)

            results[method_key] = {
                "scores": scores,
                "std": std,
                'all_outputs_stochastic':all_outputs_stochastic,
            }

        # 3. consistency (mean/std over epochs from txt files)
        elif m == "consistency":
            base_unlabelled_dir = os.path.join(
                working_directory,
                "pred",
                str(tag),
                str(exp_type),
                "unlabelled_set",
            )
            # pattern = os.path.join(base_unlabelled_dir, "*.txt")
            pattern = os.path.join(base_unlabelled_dir, "*.npy")
            epoch_files = sorted(glob.glob(pattern))

            if not epoch_files:
                raise FileNotFoundError(
                    f"No consistency prediction files found for pattern: {pattern}"
                )

            epoch_preds = []
            for fpath in epoch_files:
                arr = np.load(fpath, allow_pickle=False)
                # arr = np.loadtxt(fpath)
                arr = np.atleast_2d(arr)  # (N, C)
                epoch_preds.append(arr)

            # (M_epochs, N, C)
            epoch_preds = np.stack(epoch_preds, axis=0).astype(np.float32)
            all_outputs_stochastic = epoch_preds

            mean_scores = epoch_preds.mean(axis=0)  # (N, C)
            std_scores = epoch_preds.std(axis=0)    # (N, C)

            results[method_key] = {
                "scores": mean_scores,
                "std": std_scores,
                'all_outputs_stochastic': all_outputs_stochastic,
            }

        else:
            raise ValueError(
                f"Unknown selection method '{method}'. "
                f"Supported: probability, softmax, testing_consistency, consistency."
            )

    return results


def selection_methods(selection_method, prepared_datasets, model, working_directory, previous_config, experiment_config,
                      batch_size, output_shape, consistency_filter_steps, labelled_repeat, experiment_configs,
                      input_shape, optimizer_type, transform_funcs_names, testing_consistency_evaluation=False,
                      plot_testing_consistency=False, diagnostics_context=None):
    try:
        from mc_sensitivity_test.runtime_profiler import get_profiler
        profiler = get_profiler(diagnostics_context)
    except Exception:
        profiler = None
    profile_round = diagnostics_context.get("round") if isinstance(diagnostics_context, dict) else ""

    #labels = prepared_datasets['unlabelled']['train'][1]
    #data = prepared_datasets['unlabelled']['train'][0]
    index = {}
    scores = {}

    data_type = get_config_default_value_if_none(experiment_config, 'data_type')
    model_type = get_config_default_value_if_none(experiment_config, 'model_type')
    if "teacher" in model_type:
        # previous_config = experiment_configs[0]
        if profiler is not None:
            profiler.sync_cuda()
            _profile_start = time.perf_counter()
        model = initialize_and_load_model(previous_config['trained_model_path'], previous_config['type'],
                                          output_shape, input_shape, optimizer_type, transform_funcs_names)
        if profiler is not None:
            profiler.sync_cuda()
            profiler.add_event("model_load", time.perf_counter() - _profile_start, round_index=profile_round)
    """
    if isinstance(selection_method, str):
        np_self_labelled = create_pseudo_labels(selection_method, prepared_datasets, model, working_directory,
                                                previous_config, experiment_config, batch_size, output_shape,
                                                consistency_filter_steps, labelled_repeat, data_type=data_type,
                                                testing_consistency_evaluation=testing_consistency_evaluation,
                                                plot_testing_consistency=plot_testing_consistency)


        return np_self_labelled
    
    elif isinstance(selection_method, list):
    """

    mc_dropout_rate = get_config_default_value_if_none(experiment_config, "mc_dropout_rate")
    mc_num_passes = get_config_default_value_if_none(experiment_config, "mc_num_passes")

    if profiler is not None:
        profiler.sync_cuda()
        _profile_start = time.perf_counter()
    results = combine_selection_methods(selection_method, prepared_datasets, model, working_directory,
                                        previous_config, experiment_config, batch_size, output_shape,
                                        consistency_filter_steps, labelled_repeat, data_type=data_type,
                                        testing_consistency_evaluation=testing_consistency_evaluation,
                                        mc_dropout_rate=mc_dropout_rate,
                                        mc_num_passes=mc_num_passes)
    if profiler is not None:
        profiler.sync_cuda()
        profiler.add_event("pseudo_label_mc_scoring", time.perf_counter() - _profile_start, round_index=profile_round)

    if profiler is not None:
        _profile_start = time.perf_counter()
    np_self_labelled = select_top_k_samples_per_class(results, experiment_config['data_percentage'],
                                                      selection_method, percentage=experiment_config['percentage'],
                                                      prepared_datasets=prepared_datasets,
                                                      data_type=experiment_config['data_type'],
                                                      diagnostics_context=diagnostics_context
                                                      )
    if profiler is not None:
        profiler.add_event("sample_selection", time.perf_counter() - _profile_start, round_index=profile_round)
    return np_self_labelled


    """
    for sm in selection_method:
        np_self_labelled = create_pseudo_labels(sm, prepared_datasets, model, working_directory, previous_config,
                                                experiment_config, batch_size, output_shape,
                                                consistency_filter_steps, labelled_repeat,data_type=data_type,
                                                testing_consistency_evaluation=testing_consistency_evaluation)

        #data = np_self_labelled[0]
        #labels = np_self_labelled[1]
        index[sm] = np_self_labelled[-1]
    common_elements = reduce(np.intersect1d, index.values())
    # unlabelled_pred_prob = prediction(prepared_datasets['unlabelled']['train'][0], previous_config, batch_size)
    unlabelled_pred_prob = self_har_trainers.torch_model_predict(model, prepared_datasets['unlabelled']['train'],
                                                                 batch_size, shuffle=False)
    np_self_labelled = list(np_self_labelled)
    np_self_labelled[0] = prepared_datasets['unlabelled']['train'][0][common_elements]
    np_self_labelled[1] = unlabelled_pred_prob[common_elements]
    np_self_labelled[2] = prepared_datasets['unlabelled']['train'][1][common_elements]
    np_self_labelled[3] = common_elements
    np_self_labelled = tuple(np_self_labelled)
    """
    """
    if (selection_method != "none" and "target" in data_type and "source" in data_type):
        np_self_labelled = list(np_self_labelled)

        np_self_labelled[0] = generate_unlabelled_datasets_variations(
            np_self_labelled[0],
            prepared_datasets['labelled']['train'][0],
            labelled_repeat=labelled_repeat)['unlabelled_combined']
        np_self_labelled[1] = generate_unlabelled_datasets_variations(
            np_self_labelled[1],
            prepared_datasets['labelled']['train'][1],
            labelled_repeat=labelled_repeat)['unlabelled_combined']
        np_self_labelled[2] = generate_unlabelled_datasets_variations(
            np_self_labelled[2],
            prepared_datasets['labelled']['train'][1],
            labelled_repeat=labelled_repeat)['unlabelled_combined']

        np_self_labelled = np_self_labelled[0:2]
        np_self_labelled = tuple(np_self_labelled)

    elif (selection_method != "none" and "source" in data_type):
        np_self_labelled = list(np_self_labelled)
        np_self_labelled = np_self_labelled[0:2]
        np_self_labelled = tuple(np_self_labelled)

    elif (selection_method != "none" and "target" in data_type):
        np_self_labelled = list(np_self_labelled)

        np_self_labelled[0] = prepared_datasets['labelled']['train'][0]
        np_self_labelled[1] = prepared_datasets['labelled']['train'][1],
        np_self_labelled = tuple(np_self_labelled)

    return np_self_labelled
    """

def pick_top_samples_per_class_np(X, y_prob, num_samples_per_class=500, minimum_threshold=0, plurality_only=False,
                                  verbose=1):
    """
        Select top samples per class based on confidence scores.

        Parameters:
        - X: Input data.
        - y_prob: Predicted class probabilities for each sample.
        - num_samples_per_class: Number of samples to select per class. Default is 500.
        - minimum_threshold: Minimum confidence threshold for sample selection. Default is 0.
        - plurality_only: If True, select samples based on the plurality vote. Default is False.
        - verbose: Verbosity level for printing information. Default is 1.

        Returns:
        - Selected data and corresponding confidence scores.

        This function selects the top samples per class based on confidence scores from predicted class probabilities.
        It allows for customizing the number of samples to select and the minimum threshold for confidence.

        Usage:
        - Provide input data (X), predicted probabilities (y_prob), and set parameters to customize the selection process.
        - Example: `selected_data, selected_confidences = pick_top_samples_per_class_np(
                prepared_datasets['unlabelled_combined'],
                unlabelled_pred_prob,
                num_samples_per_class=get_config_default_value_if_none(experiment_config, 'self_training_samples_per_class'),
                minimum_threshold=get_config_default_value_if_none(experiment_config, 'self_training_minimum_confidence'),
                plurality_only=get_config_default_value_if_none(experiment_config, 'self_training_plurality_only')
            )

        Note:
        - When 'plurality_only' is True, samples are selected based on the class with the highest probability.
        - The 'verbose' parameter controls whether information is printed during the selection process.
        """

    # Create a boolean array to track whether each sample is selected overall
    is_sample_selected_overall = np.full(len(X), False, dtype=bool)

    # Determine the number of classes based on the shape of y_prob
    num_classes = y_prob.shape[-1]

    # Iterate through each class
    for c in range(num_classes):
        if verbose > 0:
            print(f"---Processing class {c}---")

        # Initialize a boolean array for the current class, initially selecting all samples
        is_sample_selected_class = np.full(len(X), True, dtype=bool)

        # Optionally, apply plurality filtering to select samples
        if plurality_only:
            is_sample_selected_class = (np.argmax(y_prob, axis=1) == c) & is_sample_selected_class
            if verbose > 0:
                print(f"Passes plurality test: {np.sum(is_sample_selected_class)}")

        # Apply a minimum threshold to select samples based on class confidence
        is_sample_selected_class = (y_prob[:, c] >= minimum_threshold) & is_sample_selected_class
        if verbose > 0:
            print(f"Passes minimum threshold: {np.sum(is_sample_selected_class)}")

        # Count the number of samples selected for the current class
        current_selection_count = np.sum(is_sample_selected_class)

        # Check if no samples passed the threshold for the current class
        if current_selection_count == 0:
            if verbose > 0:
                print(f"No sample is above threshold {minimum_threshold}")
                continue

        # Check if more samples were selected than needed for the class
        if current_selection_count > num_samples_per_class:

            # Sort the samples by class confidence and select the top num_samples_per_class
            masked_y_prob = np.where(is_sample_selected_class, y_prob[:, c], 0)
            selection_indices = np.argpartition(-masked_y_prob, num_samples_per_class)

            # Mark the selected samples for the current class, unmark the rest
            is_sample_selected_class[selection_indices[:num_samples_per_class]] = True
            is_sample_selected_class[selection_indices[num_samples_per_class:]] = False
            if verbose > 0:
                print(
                    f"Final selection for class: {np.sum(is_sample_selected_class)}, with minimum confidence : {y_prob[selection_indices[num_samples_per_class - 1], c]}")
        else:
            if verbose > 0:
                print(f"Final selection for class: {np.sum(is_sample_selected_class)}")

        # Update the overall selection array for all classes
        is_sample_selected_overall = is_sample_selected_class | is_sample_selected_overall
        if verbose > 0:
            print(f"Currnt total selection: {np.sum(is_sample_selected_overall)}")

    # Return the selected samples and their corresponding class probabilities
    return X[is_sample_selected_overall], y_prob[is_sample_selected_overall]

def select_top_k_samples_per_class_old(predictions, scores, k, selection_method, percentage=False, consistency_scores=None,
                                   consistent_predictions=None, prepared_datasets=None, data_type='targat and source'):
    """
    Selects the top `k` samples per predicted class based on a specified selection criterion.

    Args:
        predictions (numpy.ndarray): Predicted class labels (N,).
        scores (numpy.ndarray): Selection scores, either predicted probabilities (N, C) or consistency scores (N,).
        k (int): Number or present of top samples to select per class.
        selection_method (str): Selection criterion:
            - "consistency": Selects top samples based on consistency scores.
            - "probability": Selects top samples based on predicted probabilities.
        percentage (bool): Whether to select top samples per class or top percentage per class.
        consistency_scores (str): Path to consistency scores file.
        consistent_predictions (str): Path to consistent predictions file.

    Returns:
        numpy.ndarray: Indices of the selected samples.

    Raises:
        ValueError: If `selection_method` is not "consistency" or "probability".
    """
    if predictions.ndim != 1:
        one_hot_predictions = to_one_hot(predictions)
        predictions = np.argmax(predictions, axis=1)

    if consistency_scores is not None:
        scores = consistency_scores
        predictions = consistent_predictions

    # Number of classes
    num_classes = len(np.unique(predictions))

    if percentage:
        i = max(1, int((len(predictions)/num_classes) * k))  # Ensure at least one sample is selected
    else:
        i = max(1, k)

    # List to store selected indices
    selected_indices = []

    for c in range(num_classes):
        # Get indices of all samples predicted as class c
        class_indices = np.where(predictions == c)[0]

        # If no samples predicted as this class, skip
        if len(class_indices) == 0:
            continue

        # Select sorting criterion based on selection type
        if isinstance(selection_method, list):
            # Use std as the score: lower std = better (more certain).
            # Negate so that np.argsort(-sorting_scores) selects lowest std first.
            sorting_scores = -scores[class_indices, c]  # Sort by predicted testing consistency
        elif selection_method.lower() == "consistency":
            sorting_scores = scores[class_indices]  # Sort by consistency
        elif selection_method.lower() == "probability":
            sorting_scores = scores[class_indices, c]  # Sort by predicted probability
        elif selection_method.lower() == "testing consistency":
            # Use std as the score: lower std = better (more certain).
            # Negate so that np.argsort(-sorting_scores) selects lowest std first.
            sorting_scores = -scores[class_indices, c]# Sort by predicted testing consistency
        else:
            raise ValueError("Invalid selection_method. Choose 'consistency' or 'probability'.")

        # Sort indices based on selected criterion (highest first)
        sorted_indices = class_indices[np.argsort(-sorting_scores)]

        # Calculate dynamic `k` based on percentage
        # if percentage:
        #     i = max(1, int((len(predictions)/len(np.unique(predictions))) * k))  # Ensure at least one sample is selected
            # i = max(1, int(len(class_indices) * k))  # Ensure at least one sample is selected

        # Select top k samples (or all if fewer than k)
        selected_indices.extend(sorted_indices[:min(i, len(sorted_indices))])

    if prepared_datasets is None:
        return np.array(selected_indices)

    else:
        data = prepared_datasets['unlabelled']['train'][0][selected_indices]
        pseudo_label = one_hot_predictions[selected_indices]

        return combine_datasets_with_flag(data, pseudo_label, prepared_datasets, data_type, use_flag=True)
        """
        if "source" in data_type and "target" in data_type:
            data = np.concatenate([data, prepared_datasets['labelled']["train"][0]])
            pseudo_label = np.concatenate([pseudo_label, prepared_datasets['labelled']["train"][1]])

        elif "target" in data_type:
            data = prepared_datasets['labelled']["train"][0]
            pseudo_label = prepared_datasets['labelled']["train"][1]

        elif "source" in data_type:
            data = data
            pseudo_label = pseudo_label

        return data, pseudo_label
        """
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

def compute_pessimistic_scores_for_method(
    method_outputs: dict,
    confidence_level: float = 0.99,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute pessimistic scores for a single selection method based on its
    stochastic runs, in the spirit of Eq. (7) from the
    'Optimistic and Pessimistic Neural Networks' paper.

    The method can be:
        - Deterministic (e.g. standard probability):
            method_outputs["scores"] -> (N, C)
            -> treated as a single run T_m = 1.

        - Stochastic (e.g. training or testing consistency):
            method_outputs["all_outputs_stochastic"] -> (T_m, N, C)

    For each method we compute:
        mean_probs[i, k] = mean over runs    (confidence)
        std_probs[i, k]  = std over runs     (uncertainty)
        pessimistic_scores[i, k] =
            mean_probs[i, k] - z * std_probs[i, k] / sqrt(T_m),

    where:
        alpha = 1 - confidence_level
        z = Phi^{-1}(1 - alpha/2)
        Phi^{-1} is the inverse CDF of the standard normal.

    Args:
        method_outputs (dict): Dictionary containing either:
            - "all_outputs_stochastic": np.ndarray of shape (T_m, N, C), or
            - "scores": np.ndarray of shape (N, C).
        confidence_level (float): Desired confidence level (1 - alpha),
            e.g. 0.99 -> 99% CI.

    Returns:
        mean_probs (np.ndarray): (N, C) mean probabilities across runs.
        std_probs (np.ndarray):  (N, C) std across runs.
        pessimistic_scores (np.ndarray): (N, C) lower-confidence-bound scores.
    """
    # Compute z_{1 - alpha/2} for the desired CI
    alpha = 1.0 - float(confidence_level)
    z_value = float(norm.ppf(1.0 - alpha / 2.0))

    # Get runs for this method: (T_m, N, C)
    if "all_outputs_stochastic" in method_outputs:
        runs = np.asarray(method_outputs["all_outputs_stochastic"], dtype=np.float32)
        if runs.ndim != 3:
            raise ValueError(
                f"'all_outputs_stochastic' must have shape (T_m, N, C), got {runs.shape}"
            )
    elif "scores" in method_outputs:
        scores = np.asarray(method_outputs["scores"], dtype=np.float32)
        if scores.ndim != 2:
            raise ValueError(
                f"'scores' must have shape (N, C), got {scores.shape}"
            )
        # Treat deterministic scores as a single run
        runs = scores[None, ...]  # (1, N, C)
    else:
        raise ValueError(
            "method_outputs must contain either 'all_outputs_stochastic' or 'scores'."
        )

    T_m = runs.shape[0]  # number of runs for this method

    # Mean and std over runs -> (N, C)
    mean_probs = runs.mean(axis=0)
    std_probs = runs.std(axis=0)

    sqrt_Tm = np.sqrt(float(T_m))
    pessimistic_scores = mean_probs - z_value * (std_probs / sqrt_Tm)

    return mean_probs, std_probs, pessimistic_scores
import numpy as np
from typing import Dict, Any, Optional, Tuple, List

def transition_consistency(probs_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute transition consistency EXACTLY following your original loop concept.

    This is a faithful in-memory translation of:

        prev_p = None
        for t in range(T):
            current_p = argmax(probs_t)
            if prev_p is not None:
                equal = prev_p == current_p
                consistency_scores[equal] += 1
                if np.sum(consistency_scores >= 1):
                    consistent_predictions[consistency_scores >= 1] = current_p[consistency_scores >= 1]
            prev_p = current_p
        consistency_scores /= (T-1)

    Args:
        probs_seq: np.ndarray of shape (T, N, C)
            Ordered snapshots (epochs). Each snapshot is (N,C).

    Returns:
        consistency_scores: (N,) float32 in [0,1]
        consistent_predictions: (N,) float32 with NaN for samples that never had a stable transition.
    """
    probs_seq = np.asarray(probs_seq)
    if probs_seq.ndim != 3:
        raise ValueError(f"Expected probs_seq shape (T,N,C), got {probs_seq.shape}")

    num_epochs, num_samples, _ = probs_seq.shape
    if num_epochs < 2:
        raise ValueError("Need at least 2 epochs to compute consistency.")

    consistency_scores = np.zeros(num_samples, dtype=np.float32)
    consistent_predictions = np.full((num_samples,), np.nan, dtype=np.float32)

    mean_predictions = np.mean(probs_seq, axis=0)
    mean_p = np.argmax(mean_predictions, axis=1)
    # for step zero
    prev_predictions = mean_predictions
    prev_p = mean_p

    for epoch in range(num_epochs):
        current_predictions = probs_seq[epoch]  # (N,C)
        current_p = np.argmax(current_predictions, axis=1)  # (N,)

        equal = ((mean_p == current_p) & (prev_p == current_p))
        consistency_scores[equal] += 1.0

        # if prev_predictions is not None:
        #     equal = prev_p == current_p
            # increment where equal
            # consistency_scores[equal] += 1.0

            # same condition as your code
            # if np.sum(consistency_scores >= 1):
            #     mask = (consistency_scores >= 1)
                # consistent_predictions[mask] = current_p[mask].astype(np.float32)

        prev_predictions = current_predictions
        prev_p = current_p

    consistent_predictions = mean_p
    # consistency_scores = consistency_scores / float(num_epochs - 1)
    consistency_scores = consistency_scores / float(num_epochs)
    return consistency_scores.astype(np.float32), consistent_predictions.astype(np.float32)

def compute_majority_vote_scores_fast(
    predictions: Dict[str, Dict[str, Any]],
    num_samples: int,
    num_classes: int,
    use_methods: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fast majority-vote over runs (argmax per run, then mode), vectorized using np.bincount.

    A "run" comes from:
      - all_outputs_stochastic: (R, N, C) -> R runs
      - scores: (N, C) -> treated as 1 run

    Returns:
        majority_labels: (N,) int64
        agreement_frac: (N,) float32
    """
    hard_runs = []

    for method_name, method_outputs in predictions.items():
        if use_methods is not None and method_name not in use_methods:
            continue
        if not isinstance(method_outputs, dict):
            continue

        if "all_outputs_stochastic" in method_outputs:
            runs = np.asarray(method_outputs["all_outputs_stochastic"], dtype=np.float32)
        elif "scores" in method_outputs:
            scores = np.asarray(method_outputs["scores"], dtype=np.float32)
            runs = scores[None, ...]  # (1,N,C)
        else:
            continue

        if runs.ndim != 3 or runs.shape[1:] != (num_samples, num_classes):
            raise ValueError(
                f"Method '{method_name}': expected (*,{num_samples},{num_classes}), got {runs.shape}."
            )

        hard_runs.append(np.argmax(runs, axis=2).astype(np.int64))  # (R_m, N)

    if not hard_runs:
        raise ValueError("No runs found for majority voting.")

    all_hard = np.concatenate(hard_runs, axis=0)  # (R, N)
    R = all_hard.shape[0]

    offsets = (np.arange(num_samples, dtype=np.int64) * num_classes)[None, :]  # (1, N)
    flat_idx = (all_hard + offsets).ravel()  # (R*N,)

    counts = np.bincount(flat_idx, minlength=num_samples * num_classes).reshape(num_samples, num_classes)
    majority_labels = counts.argmax(axis=1).astype(np.int64)
    max_counts = counts[np.arange(num_samples), majority_labels].astype(np.float32)
    agreement_frac = (max_counts / float(R)).astype(np.float32)

    return majority_labels, agreement_frac


def select_top_k_samples_per_class(
    predictions: Dict[str, Dict[str, Any]],
    k: int,
    selection_method=None,              # kept for backward compatibility (ignored)
    percentage: bool = False,
    consistency_scores=None,            # deprecated (ignored)
    consistent_predictions=None,        # deprecated (ignored)
    prepared_datasets=None,
    data_type: str = "targat and source",
    confidence_level: float = 0.99,
    num_samples: Optional[int] = None,
    num_classes: Optional[int] = None,
    selection_strategy: str = "transition_consistency",
    # --- REQUIRED for transition consistency mode ---
    transition_seq_method: Optional[str] = None,
    # If True: for samples with NaN preds (no stable transition), fall back to mean argmax labels.
    # Keeps per-class selection from becoming empty.
    fallback_for_unstable: bool = True,
    diagnostics_context: Optional[dict] = None,
):
    """
    Select top-k per predicted class with FOUR strategies:

    1) "mean":
       pred_labels = argmax(combined_mean_probs)
       class_scores = combined_mean_probs[:, c]

    2) "pessimistic":
       pred_labels = argmax(combined_mean_probs)
       class_scores = combined_pess_scores[:, c]

    3) "majority":
       pred_labels = mode(argmax over runs)
       class_scores = agreement fraction over runs

    4) "consistency" (your compute_consistency concept):
       Uses ONLY predictions[transition_seq_method]["all_outputs_stochastic"] as the ordered sequence (T,N,C):
         - scores, preds = transition_consistency(all_outputs_stochastic)
         - pred_labels from preds where stable; optionally fallback for NaNs.
         - class_scores = scores (per-sample), ranked within class.

    Requires in your project:
        compute_pessimistic_scores_for_method(...)
        to_one_hot(...)
        combine_datasets_with_flag(...)
    """
    if not isinstance(predictions, dict):
        raise TypeError("`predictions` must be a dict of method outputs.")

    # --------------------------------------------------------------
    # 1) Aggregate mean + pessimistic across methods (for mean/pess & fallback labels)
    # --------------------------------------------------------------
    per_method_means = []
    per_method_pess_scores = []
    per_method_stds = []

    for method_name, method_outputs in predictions.items():
        if not isinstance(method_outputs, dict):
            continue
        if "scores" not in method_outputs and "all_outputs_stochastic" not in method_outputs:
            continue

        mean_probs, std_probs, pess_scores = compute_pessimistic_scores_for_method(
            method_outputs, confidence_level=confidence_level
        )

        if num_samples is None or num_classes is None:
            num_samples, num_classes = mean_probs.shape

        if mean_probs.shape != (num_samples, num_classes):
            raise ValueError(
                f"Method '{method_name}' has shape {mean_probs.shape}, expected ({num_samples}, {num_classes})."
            )

        per_method_means.append(mean_probs)
        per_method_pess_scores.append(pess_scores)
        per_method_stds.append(std_probs)

    if not per_method_means:
        raise ValueError("No valid probabilistic methods found in `predictions` to aggregate.")

    combined_mean_probs = np.stack(per_method_means, axis=0).mean(axis=0)           # (N,C)
    combined_pess_scores = np.stack(per_method_pess_scores, axis=0).mean(axis=0)    # (N,C)
    combined_std_probs = np.stack(per_method_stds, axis=0).mean(axis=0)             # (N,C)

    # --------------------------------------------------------------
    # 2) Choose strategy
    # --------------------------------------------------------------
    strategy = str(selection_strategy).strip().lower()

    score_matrix = None         # (N,C)
    score_vector = None         # (N,)
    pred_labels = None          # (N,)
    one_hot_predictions = None  # (N,C)

    if strategy in ("mean", "mean_probs", "mean_probs_over_runs"):
        pred_labels = np.argmax(combined_mean_probs, axis=1)
        one_hot_predictions = to_one_hot(combined_mean_probs)
        score_matrix = combined_mean_probs

    elif strategy in ("pessimistic", "pess", "pessimistic_scores"):
        pred_labels = np.argmax(combined_mean_probs, axis=1)
        one_hot_predictions = to_one_hot(combined_mean_probs)
        score_matrix = combined_pess_scores

    elif strategy in ("majority", "vote", "majority_vote", "majority_vote_over_runs"):
        majority_labels, agreement_frac = compute_majority_vote_scores_fast(
            predictions=predictions,
            num_samples=num_samples,
            num_classes=num_classes,
        )
        pred_labels = majority_labels
        one_hot_predictions = np.eye(num_classes, dtype=np.float32)[majority_labels]
        score_vector = agreement_frac


    elif strategy in ("consistency", "transition_consistency", "compute_consistency", "consistency_transition"):

        if 'probability' in method_name:
            probs_seq = method_outputs["scores"]
            scores, preds = np.max(probs_seq, axis=1), np.argmax(probs_seq, axis=1)
        else:
            probs_seq = method_outputs['all_outputs_stochastic']
            scores, preds = transition_consistency(probs_seq)

        score_vector = scores

        # Labels: your consistent_predictions where available; fallback to mean argmax for NaNs

        fallback = np.argmax(combined_mean_probs, axis=1).astype(np.int64)

        pred_labels = fallback.copy()

        stable_mask = ~np.isnan(preds)

        pred_labels[stable_mask] = preds[stable_mask].astype(np.int64)

        one_hot_predictions = np.eye(num_classes, dtype=np.float32)[pred_labels]


    else:
        raise ValueError(
            f"Unknown selection_strategy='{selection_strategy}'. "
            f"Use one of: mean, pessimistic, majority, consistency."
        )

    # --------------------------------------------------------------
    # 3) Per-class budget
    # --------------------------------------------------------------
    if percentage:
        i = max(1, int((num_samples / num_classes) * k))
    else:
        i = max(1, int(k))

    # --------------------------------------------------------------
    # 4) Per-class selection
    # --------------------------------------------------------------
    selected_indices = []

    for c in range(num_classes):
        class_indices = np.where(pred_labels == c)[0]
        if class_indices.size == 0:
            continue

        if score_vector is not None:
            class_scores = score_vector[class_indices]      # (Nc,)
        else:
            class_scores = score_matrix[class_indices, c]   # (Nc,)

        sorted_idx = class_indices[np.argsort(-class_scores)]
        selected_indices.extend(sorted_idx[: min(i, sorted_idx.size)])

    selected_indices = np.asarray(selected_indices, dtype=np.int64)

    if diagnostics_context is not None and prepared_datasets is not None:
        try:
            from mc_sensitivity_test import sensitivity_io
            # Target labels are read post-hoc for diagnostics only; they do not affect ranking or training.
            reliability_scores = score_vector if score_vector is not None else np.max(score_matrix, axis=1)
            sensitivity_io.save_pseudo_label_diagnostics(
                diagnostics_context,
                prepared_datasets["unlabelled"]["train"][1],
                pred_labels,
                selected_indices,
                reliability_scores,
                combined_mean_probs,
                std_prob=combined_std_probs,
            )
        except Exception as exc:
            print(f"WARNING: failed to save pseudo-label diagnostics: {exc}")

    # --------------------------------------------------------------
    # 5) Return indices or combined dataset
    # --------------------------------------------------------------
    if prepared_datasets is None:
        return selected_indices

    data = prepared_datasets["unlabelled"]["train"][0][selected_indices]
    pseudo_label = one_hot_predictions[selected_indices]
    try:
        from mc_sensitivity_test.runtime_profiler import get_profiler
        profiler = get_profiler(diagnostics_context)
    except Exception:
        profiler = None
    if profiler is not None:
        _profile_start = time.perf_counter()
    combined = combine_datasets_with_flag(
        data, pseudo_label, prepared_datasets, data_type, use_flag=True
    )
    if profiler is not None:
        profiler.add_event(
            "dataset_combination",
            time.perf_counter() - _profile_start,
            round_index=diagnostics_context.get("round") if isinstance(diagnostics_context, dict) else "",
            selected_samples=len(selected_indices),
            combined_samples=len(combined[0]) if isinstance(combined, tuple) else "",
        )
    return combined

def combine_datasets_with_flag(data, pseudo_label, prepared_datasets, data_type, use_flag=True):
    """
    Combine source and target datasets, and add a flag indicating the origin.

    Args:
        data (np.ndarray): Target dataset samples.
        pseudo_label (np.ndarray): Labels for target dataset.
        prepared_datasets (dict): Dictionary containing source ('labelled') datasets.
        data_type (str): Specifies which datasets to use ('source', 'target', or both).
        use_flag (bool): Whether to create and return the source/target flag.

    Returns:
        combined_data (np.ndarray): Concatenated data.
        combined_labels (np.ndarray): Concatenated labels.
        flags (np.ndarray or None): 0 for source, 1 for target (if use_flag is True, else None).
    """

    flags = None  # Initialize flags

    if "source" in data_type and "target" in data_type:
        source_data, source_labels = prepared_datasets['labelled']["train"]

        combined_data = np.concatenate([data, source_data], axis=0)
        combined_labels = np.concatenate([pseudo_label, source_labels], axis=0)

        if use_flag:
            target_flags = np.ones(len(data), dtype=int)    # 1 for target
            source_flags = np.zeros(len(source_data), dtype=int)  # 0 for source
            flags = np.concatenate([target_flags, source_flags], axis=0)

    elif "target" in data_type:
        combined_data = data
        combined_labels = pseudo_label

        if use_flag:
            flags = np.ones(len(combined_data), dtype=int)  # All target

    else:
        # If data_type is not recognized, return source data by default
        combined_data = prepared_datasets['labelled']["train"][0]
        combined_labels = prepared_datasets['labelled']["train"][1]

        if use_flag:
            flags = np.zeros(len(combined_data), dtype=int)  # All source

    return combined_data, combined_labels, flags
