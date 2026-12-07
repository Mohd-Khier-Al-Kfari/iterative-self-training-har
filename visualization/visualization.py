# Paper: Al Kfari, M. K., Moya Rueda, F., and Lüdtke, S. (2027). Iterative Self-Training for Unsupervised Domain Adaptation in Human Activity Recognition. ACM SAC 2027.
# DOI: https://doi.org/10.1145/3863959.3873432
# Attribution and license notices: NOTICE.md

# import matplotlib
# matplotlib.use('Agg')  # Use a non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import samples_selection
import self_har_utilities
import os
import pprint
import re
import json
from self_har_utilities import evaluate_model_simple, convert_experiment_configs
from samples_selection import select_top_k_samples_per_class

def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return array[idx], idx

def find_nearest_bounds(array, target_value):
    """
    Find the nearest lower and upper bounds in the array relative to a target value.

    Args:
        array (array-like): A list or NumPy array of numeric values.
        target_value (float or int): The value to find bounds around.

    Returns:
        tuple: ((lower_value, lower_index), (upper_value, upper_index))
            - lower_value: largest value <= target_value
            - upper_value: smallest value >= target_value
            - lower_index and upper_index are their positions in the original array
            - If no lower or upper exists, the corresponding value and index are None
    """
    array = np.asarray(array)
    diffs = array - target_value

    lower_candidates = array[diffs <= 0]
    upper_candidates = array[diffs >= 0]

    lower_value = lower_candidates.max() if lower_candidates.size > 0 else None
    upper_value = upper_candidates.min() if upper_candidates.size > 0 else None

    lower_index = np.where(array == lower_value)[0][0] if lower_value is not None else None
    upper_index = np.where(array == upper_value)[0][0] if upper_value is not None else None

    return (lower_value, lower_index), (upper_value, upper_index)


def select_indices_near_target_count(candidate_dict, class_id, count_array, target_count):
    """
    Select sample indices for a given class, aiming to match a target count as closely as possible
    by combining samples from lower and upper bound candidates if needed.
    Falls back to whichever bound exists if only one is available.

    Args:
        candidate_dict (dict[int, tuple[dict, dict]]): A dictionary where each entry is:
            - A count dictionary: count_dict[class_id] gives number of samples for that class.
            - An index dictionary: index_dict[class_id] gives list of indices for that class.
        class_id (int): The class for which we want to select samples.
        count_array (list[int] or np.ndarray): Array of available sample counts for the given class.
        target_count (int): The desired number of samples to select.

    Returns:
        np.ndarray: An array of up to `target_count` indices for the given class.
    """

    (lower_value, lower_index), (upper_value, upper_index) = find_nearest_bounds(count_array, target_count)

    selected_indices = []

    if lower_index is not None:
        lower_indices = candidate_dict[lower_index][1][class_id]
        selected_indices = list(lower_indices)
    elif upper_index is not None:
        upper_indices = candidate_dict[upper_index][1][class_id]
        selected_indices = list(upper_indices)
    else:
        raise ValueError("Neither lower nor upper indices available.")

    # Supplement with upper if lower isn't enough
    if lower_index is not None and upper_index is not None and lower_value < target_count:
        upper_indices = candidate_dict[upper_index][1][class_id]
        remaining_count = target_count - len(selected_indices)
        additional_indices = list(set(upper_indices) - set(selected_indices))

        selected_indices += additional_indices[:remaining_count]

    # Trim or warn if still underfilled
    if len(selected_indices) > target_count:
        selected_indices = selected_indices[:target_count]
    elif len(selected_indices) < target_count:
        pass
        # print(f"⚠️ Warning: Only {len(selected_indices)} indices available for class {class_id}, "
        #       f"target was {target_count}.")

    return len(selected_indices), np.array(selected_indices)

def plot_performance_vs_samples_of_consistency_over_time(y_pred, y_true, dataset, steps=1000, num_activity=4,
                                                         eval_type='F1 Weighted', dataset_name="",
                                                         dataset_type="Source", working_directory="", model="",
                                                         verbose=1, plot_bad_samples=False, step=1):
    """
    Plot the performance of selected samples vs. number of samples for the dataset.

    Args:
    - y_pred (numpy.ndarray): Array of predicted labels.
    - y_true (numpy.ndarray): Array of true labels.
    - dataset (numpy.ndarray): Input dataset.
    - steps (int): Number of steps for the selection process.
    - num_activity (int): Number of activity classes.
    - eval_type (str): Type of evaluation metric (e.g., 'F1 Weighted').
    - dataset_name (str): Name of the dataset.
    - dataset_type (str): Type of the dataset (e.g., 'Unlabelled').
    - working_directory (str): Path to the working directory.
    - model (str): Model name.

    Returns:
    None
    """
    # use the info in the dic to select the samples for example if I want to select the last value (1) start from the end  and ask gpt to select the closest samples values from the dic and then select the exact value from the selected ones and try to that without looping over the data.
    # Get selected samples
    selected_good_samples_per_class_dic, selected_bad_samples_per_class_dic = samples_selection.select_samples(
        y_pred=y_pred, y_true=y_true, dataset=dataset, steps=steps, num_activity=num_activity, num_samples_per_class=0,
        plot=True)

    # Find the maximum number of samples per class
    max_samples_per_class = np.max(np.unique(np.argmax(y_pred, axis=1), return_counts=True)[1])

    # Initialize lists to track the performance for the number of good and bad samples per class
    good_performance_values = []
    bad_performance_values = []
    samples_percentage = []
    num_samples_per_class_list = []

    # Initialize dictionaries to track the number of good and bad samples per class
    number_of_good_samples_per_class = {class_label: np.inf for class_label in range(num_activity)}
    selected_good_samples_per_class = {class_label: np.nan for class_label in range(num_activity)}
    number_of_bad_samples_per_class = {class_label: np.inf for class_label in range(num_activity)}
    selected_bad_samples_per_class = {class_label: np.nan for class_label in range(num_activity)}

    count_array_of_good_samples_per_class = {class_label: [] for class_label in range(num_activity)}
    count_array_of_bad_samples_per_class = {class_label: [] for class_label in range(num_activity)}
    for item in range(num_activity):
        for i in range(len(selected_good_samples_per_class_dic)):
            count_array_of_good_samples_per_class[item].append(int(selected_good_samples_per_class_dic[i][0][item]))
            count_array_of_bad_samples_per_class[item].append(int(selected_bad_samples_per_class_dic[i][0][item]))


    # Create directory to save plots and data
    plots_directory = os.path.join(working_directory, "plots/consistency over time")
    os.makedirs(f"{plots_directory}", exist_ok=True)
    shortened_model_name  = re.sub(r'^[\d\-_]+', '', model)
    data_directory = os.path.join(plots_directory,
                                  f'{dataset_type} Dataset ({dataset_name.replace("_processed", "")})')
    os.makedirs(f"{data_directory}", exist_ok=True)


    all_values = {
        "data": {"unfiltered_y_pred": y_pred.tolist(),
                 "unfiltered_y_true": y_true.tolist(),
                 "unfiltered_data": dataset.tolist(), }}
    # Loop over the range of samples per class
    for num_samples_per_class in np.arange(1, max_samples_per_class + 1, step):
        # while True:
        #     stop = True

        # Iterate over the unique items and their counts
        for item in range(num_activity):
            number_of_good_samples_per_class[item], selected_good_samples_per_class[item] = (
                select_indices_near_target_count(selected_good_samples_per_class_dic, item,
                                                 count_array_of_good_samples_per_class[item], num_samples_per_class))

            number_of_bad_samples_per_class[item], selected_bad_samples_per_class[item] = (
                select_indices_near_target_count(selected_bad_samples_per_class_dic, item,
                                                 count_array_of_bad_samples_per_class[item], num_samples_per_class))

        # Initialize lists to store true and predicted labels for selected good and bad samples
        y_true_bad_list = []
        y_pred_bad_list = []
        y_true_good_list = []
        y_pred_good_list = []

        # Iterate over each class to concatenate true and predicted labels
        for item in range(num_activity):
            if np.sum(np.isnan(selected_bad_samples_per_class[item]))==0:
                y_true_bad_list.append(y_true[selected_bad_samples_per_class[item], :])
                y_pred_bad_list.append(y_pred[selected_bad_samples_per_class[item], :])
            if np.sum(np.isnan(selected_good_samples_per_class[item]))==0:
                y_true_good_list.append(y_true[selected_good_samples_per_class[item], :])
                y_pred_good_list.append(y_pred[selected_good_samples_per_class[item], :])

        # Concatenate the selected samples of y_true and y_pred for good and bad samples
        filtered_bad_y_true = np.concatenate(y_true_bad_list, axis=0)
        filtered_bad_y_pred = np.concatenate(y_pred_bad_list, axis=0)
        filtered_good_y_true = np.concatenate(y_true_good_list, axis=0)
        filtered_good_y_pred = np.concatenate(y_pred_good_list, axis=0)

        # Evaluate model performance for good and bad samples
        eval_bad = self_har_utilities.evaluate_model_simple(filtered_bad_y_pred, filtered_bad_y_true, is_one_hot=True)
        eval_good = self_har_utilities.evaluate_model_simple(filtered_good_y_pred, filtered_good_y_true, is_one_hot=True)

        # Append performance values for good and bad samples
        good_performance_values.append(eval_good[eval_type])
        bad_performance_values.append(eval_bad[eval_type])

        percentage = round(len(filtered_good_y_pred) / len(y_pred), 4)
        # samples_percentage.append(percentage)
        num_samples_per_class_list.append(num_samples_per_class)
        # percentage = round(num_samples_per_class / max_samples_per_class, 4)
        selected_good_indices = np.concatenate(
            [v for v in selected_good_samples_per_class.values() if isinstance(v, (np.ndarray, list)) and len(v) > 0])

        all_values[f"{int(num_samples_per_class)} samples per-class"] = {
            "percentage": int(num_samples_per_class) / max_samples_per_class,
            "num_samples_per_class": int(num_samples_per_class),
            "selected_good_indices": selected_good_indices.tolist(),
            # "selected_good_samples_per_class": {k: v.tolist() for k, v in selected_good_samples_per_class.items()},
        }
    num_samples_per_class_list = np.array(num_samples_per_class_list)  # Convert list to NumPy array
    samples_percentage = (num_samples_per_class_list / max_samples_per_class)

    # Define the save path with the desired format
    save_path = os.path.join(data_directory, f"{model}.json")

    # Save the dictionary as JSON
    with open(save_path, "w") as f:
        json.dump(all_values, f)

    # Evaluate performance for unfiltered samples
    unfiltered_performance = self_har_utilities.evaluate_model_simple(y_pred, y_true, is_one_hot=True)[eval_type]
    # num_samples_per_class_list = np.arange(1, max_samples_per_class, step)
    # samples_percentage = (num_samples_per_class_list / max_samples_per_class)

    # Plot the performance vs. number of samples
    plt.figure(figsize=(8, 6))
    plt.plot(samples_percentage, good_performance_values, color='g', label="Performance of Selected Good Samples")
    # plt.plot(num_samples_per_class_list, good_performance_values, color='g', label='Performance of Selected Good Samples')
    if plot_bad_samples:
        plt.plot(samples_percentage, bad_performance_values, color='r', label='Performance of Selected Bad Samples')
        # plt.plot(num_samples_per_class_list, bad_performance_values, color='r', label='Performance of Selected Bad Samples')
    plt.axhline(y=unfiltered_performance, color='b', linestyle='--', label='Performance of Unfiltered Samples')
    # plt.ylim(0, 1)
    # plt.xlabel(fr"Number of Selected Samples per Class based on Consistency Over Time")
    plt.xlabel(fr"Percentage of Selected Samples per Class based on Consistency Over Time")
    plt.ylabel(eval_type)
    plt.title(f'{dataset_type} Dataset ({dataset_name.replace("_processed", "")}) {shortened_model_name}')
    plt.grid(True)
    plt.legend()
    plt.savefig(f'{plots_directory}/{dataset_type} Dataset ({dataset_name.replace("_processed", "")})  {model}.png')
    plt.show()
    plt.close()

    # Concatenate the lists
    all_results = {
        'unfiltered_performance': unfiltered_performance,
        'good_performance_values': good_performance_values,
        'bad_performance_values': bad_performance_values,
        'range_values': list(num_samples_per_class_list),
        'samples_percentage':samples_percentage,
    }

    result_plot_path = os.path.join(plots_directory, f'{dataset_name.replace("_processed", "")} {model}.txt')
    with open(result_plot_path, 'w') as f:
        structured = pprint.pformat(all_results, indent=4, sort_dicts=False)
        f.write(structured)
    # Save as JSON
    result_summary_json = os.path.join(plots_directory, f'{dataset_name.replace("_processed", "")} {model}.json')
    with open(result_summary_json, 'w') as f:
        structured = self_har_utilities.convert_experiment_configs(all_results)
        json.dump(structured, f, indent=4)

    if verbose > 0:
        print("Saved plot results to ", result_plot_path)

def plot_performance_vs_selection(y_pred, y_true, eval_type='F1 Weighted', dataset_name="", dataset_type="Source",
                                  working_directory="", model="", selection_type="Probability",tag="",
                                  experiment_type="", verbose=1, plot_bad_samples=False):
    """
    Plot the performance of selected samples based on threshold vs. probability or consistency for the dataset.

    Args:
    - y_pred (numpy.ndarray): Array of predicted labels.
    - y_true (numpy.ndarray): Array of true labels.
    - eval_type (str): Type of evaluation metric (e.g., 'F1 Weighted').
    - dataset_name (str): Name of the dataset.
    - working_directory (str): Path to the working directory.
    - model (str): Model name.
    - selection_type (str): Type of data being plotted (e.g., 'Probability').
    - tag (str): Additional tag for file paths.
    - experiment_type (str): Type of experiment.

    Returns:
    None
    """
    if selection_type.lower() == "probability":
        sample_array = np.max(y_pred, axis=1)
        thresholds = np.arange(0, 1.005, 0.005)

    elif selection_type.lower() == "consistency":
        thresholds = np.arange(0, 1.005, 0.005)
        if dataset_type.lower()  == "source":
            consistency_scores = np.loadtxt(
                fr"{working_directory}/pred/{tag}/{experiment_type}/test_set/consistency/scores.txt")

        elif dataset_type.lower() == "target":
            consistency_scores = np.loadtxt(
                fr"{working_directory}/pred/{tag}/{experiment_type}/unlabelled_set/consistency/scores.txt")
        sample_array = consistency_scores

    good_performance_values = []
    bad_performance_values = []

    # Iterate over thresholds from 0 to 1 with step 0.005
    for threshold in thresholds:
        # Find indices where values are above the current threshold
        indices_above_threshold = np.where(sample_array >= threshold)[0]
        indices_below_threshold = np.where(sample_array <= threshold)[0]

        # Evaluate model performance for good and bad samples
        eval_good = self_har_utilities.evaluate_model_simple(y_pred[indices_above_threshold],
                                                             y_true[indices_above_threshold],
                                                             is_one_hot=True)
        eval_bad = self_har_utilities.evaluate_model_simple(y_pred[indices_below_threshold],
                                                            y_true[indices_below_threshold],
                                                            is_one_hot=True)

        # Append performance values for good and bad samples
        good_performance_values.append(eval_good[eval_type])
        bad_performance_values.append(eval_bad[eval_type])

    # Evaluate performance for unfiltered samples
    unfiltered_performance = self_har_utilities.evaluate_model_simple(y_pred, y_true, is_one_hot=True)[eval_type]

    # Create directory to save plots
    plots_directory = os.path.join(working_directory, f"plots/{selection_type.lower()}")
    os.makedirs(f"{plots_directory}", exist_ok=True)
    shortened_model_name  = re.sub(r'^[\d\-_]+', '', model)

    # Plot the performance vs. number of samples
    plt.figure(figsize=(8, 6))
    plt.plot(thresholds, good_performance_values, color='g', label='Performance of Selected Good Samples')
    if plot_bad_samples:
        plt.plot(thresholds, bad_performance_values, color='r', label='Performance of Selected Bad Samples')
    plt.axhline(y=unfiltered_performance, color='b', linestyle='--', label='Performance of Unfiltered Samples')
    # plt.ylim(0, 1)
    plt.xlabel(selection_type)
    plt.ylabel(eval_type)
    plt.title(f'{dataset_type} Dataset ({dataset_name.replace("_processed", "")}) {shortened_model_name}')
    plt.grid(True)
    plt.legend()
    plt.savefig(f'{plots_directory}/{dataset_type} Dataset ({dataset_name.replace("_processed", "")}) {model}.png')
    plt.show()
    plt.close()

    # Concatenate the lists
    all_results = {
        'unfiltered_performance':unfiltered_performance,
        'good_performance_values': good_performance_values,
        'bad_performance_values': bad_performance_values,
        'range_values': list(thresholds),
    }

    result_plot_path = os.path.join(plots_directory, f'{dataset_name.replace("_processed", "")} {model}.txt')
    with open(result_plot_path, 'w') as f:
        structured = pprint.pformat(all_results, indent=4, sort_dicts=False)
        f.write(structured)
    # Save as JSON
    result_summary_json = os.path.join(plots_directory, f'{dataset_name.replace("_processed", "")} {model}.json')
    with open(result_summary_json, 'w') as f:
        structured = self_har_utilities.convert_experiment_configs(all_results)
        json.dump(structured, f, indent=4)

    if verbose > 0:
        print("Saved plot results to ", result_plot_path)

def plot_performance_vs_top_k_selected_per_class (y_pred, y_true, data, eval_type='F1 Weighted', dataset_name="",
                                                  dataset_type="Source", working_directory="", model="",
                                                  selection_type="Probability",tag="", experiment_type="", verbose=1,
                                                  step=1, plot_bad_samples=False, percentage=True, vars=None):
    """
    Plots performance vs. number of samples per class.

    Args:
        y_pred (numpy.ndarray): Predicted probabilities.
        y_true (numpy.ndarray): True labels (one-hot encoded).
        eval_type (str): Evaluation metric (default: "F1 Weighted").
    """
    if selection_type.lower() == "probability":
        predictions = np.argmax(y_pred, axis=1)
        scores = y_pred

    elif selection_type.lower() == "consistency":
        # thresholds = np.arange(0, 1.005, 0.005)
        if dataset_type.lower()  == "source":
            consistency_scores = np.loadtxt(
                fr"{working_directory}/pred/{tag}/{experiment_type}/test_set/consistency/scores.txt")
            consistency_predictions = np.loadtxt(
                fr"{working_directory}/pred/{tag}/{experiment_type}/test_set/consistency/predictions.txt")

        elif dataset_type.lower() == "target":
            consistency_scores = np.loadtxt(
                fr"{working_directory}/pred/{tag}/{experiment_type}/unlabelled_set/consistency/scores.txt")
            consistency_predictions = np.loadtxt(
                fr"{working_directory}/pred/{tag}/{experiment_type}/unlabelled_set/consistency/predictions.txt")
        predictions = consistency_predictions
        scores = consistency_scores

    elif selection_type.lower() == "testing consistency" and vars!=None:
        predictions, scores = samples_selection.selection_methods(*vars, plot_testing_consistency=True)
        predictions = np.argmax(predictions, axis=1)

    # Convert one-hot encoded y_true to class labels
    y_true_labels = np.argmax(y_true, axis=1)

    # Compute full dataset performance (without selection)
    unfiltered_performance = self_har_utilities.evaluate_model_simple(predictions, y_true_labels,
                                                                      is_one_hot=False)[eval_type]

    # Initialize lists to store results
    num_samples_per_class_list = []
    good_performance_values = []
    all_values = {
        "data": {"unfiltered_y_pred": y_pred.tolist(),
                 "unfiltered_y_true": y_true.tolist(),
                 "unfiltered_data": data.tolist(), }}

    # Get max number of samples in any class
    max_samples_per_class = max(np.bincount(np.argmax(y_pred, axis=1)))

    for num_samples_per_class in np.arange(1, max_samples_per_class + 1, step):
    # for k in np.arange(0, len(y_pred), step):
        selected_good_indices = samples_selection.select_top_k_samples_per_class(predictions, scores,
                                                                                 num_samples_per_class, selection_type,
                                                                                 percentage=False)
        if len(selected_good_indices) == 0:
            continue  # Skip if no samples are selected

        selected_preds = predictions[selected_good_indices]
        selected_true = y_true_labels[selected_good_indices]
        selected_data = data[selected_good_indices]

        # Compute F1 score for selected samples
        f1 = self_har_utilities.evaluate_model_simple(selected_preds, selected_true, is_one_hot=False)[eval_type]

        num_samples_per_class_list.append(num_samples_per_class)
        good_performance_values.append(f1)
        all_values[f"{int(num_samples_per_class)} samples per-class"] = {
            "percentage": int(num_samples_per_class) / max_samples_per_class,
            "num_samples_per_class": int(num_samples_per_class),
            "selected_good_indices": selected_good_indices.tolist(),
            # "selected_good_samples_per_class": {k: v.tolist() for k, v in selected_good_samples_per_class.items()},
        }

    num_samples_per_class_list = np.array(num_samples_per_class_list)  # Convert list to NumPy array
    samples_percentage = (num_samples_per_class_list / max_samples_per_class)

    # Create directory to save plots
    plots_directory = (os.path.join
                       (working_directory, f"plots/number_of_samples_per_class_selected_based_on_"
                                                      f"{selection_type.lower()}"))
    os.makedirs(plots_directory, exist_ok=True)
    shortened_model_name  = re.sub(r'^[\d\-_]+', '', model)
    data_directory = os.path.join(plots_directory,
                                  f'{dataset_type} Dataset ({dataset_name.replace("_processed", "")})')
    os.makedirs(f"{data_directory}", exist_ok=True)

    # Define the save path with the desired format
    save_path = os.path.join(data_directory, f"{model}.json")

    # Save the dictionary as JSON
    # with open(save_path, "w") as f:
    #     json.dump(all_values, f)

    # Plot results
    plt.figure(figsize=(8, 6))
    plt.plot(samples_percentage, good_performance_values, 'g-', label="Performance of Selected Good Samples")
    # plt.plot(num_samples_per_class_list, good_performance_values, 'g-', label="Performance of Selected Good Samples")
    plt.axhline(y=unfiltered_performance, color='b', linestyle='--', label="Performance of Unfiltered Samples")
    # plt.ylim(0, 1)
    # plt.xlabel(fr"Number of Selected Samples per Class based on {selection_type}")
    plt.xlabel(fr"Percentage of Selected Samples per Class based on {selection_type}")
    plt.ylabel(eval_type)
    plt.title(f'{dataset_type} Dataset ({dataset_name.replace("_processed", "")}) {shortened_model_name}')
    plt.legend()
    plt.grid(True)

    # Save and show the plot
    plot_path = os.path.join(plots_directory, f'{dataset_type} Dataset ({dataset_name.replace("_processed", "")}) {model}.png')
    plt.savefig(plot_path)
    plt.show()
    plt.close()

    # Save structured data
    all_results = {
        'unfiltered_performance': unfiltered_performance,
        'good_performance_values': good_performance_values,
        # 'range_values': num_samples_per_class_list,
        'range_values': list(num_samples_per_class_list),
        'samples_percentage':samples_percentage,
    }

    def ensure_unique_filepath(path):
        """Return a unique file path by adding a number if it already exists."""
        base, ext = os.path.splitext(path)
        counter = 1
        new_path = path
        while os.path.exists(new_path):
            new_path = f"{base} {counter}{ext}"
            counter += 1
        return new_path

    result_plot_path = os.path.join(plots_directory, f'{dataset_name.replace("_processed", "")} {model}.txt')
    result_plot_path = ensure_unique_filepath(result_plot_path)
    with open(result_plot_path, 'w') as f:
        structured = pprint.pformat(all_results, indent=4, sort_dicts=False)
        f.write(structured)
    # Save as JSON
    result_summary_json = os.path.join(plots_directory, f'{dataset_name.replace("_processed", "")} {model}.json')
    result_summary_json = ensure_unique_filepath(result_summary_json)
    with open(result_summary_json, 'w') as f:
        structured = self_har_utilities.convert_experiment_configs(all_results)
        json.dump(structured, f, indent=4)

    if verbose > 0:
        print("Saved plot results to ", result_plot_path)