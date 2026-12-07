import os
import pandas as pd
import json
import ast
import matplotlib.pyplot as plt
import seaborn as sns
import re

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

def plot_results(df, dataset_name, experiment_config, type="Target Dataset", working_directory=""):

    # Assuming df is your DataFrame and other variables are defined
    plt.figure(figsize=(20, 12))
    # Set index and plot

    df.set_index(type, inplace=True)

    ax = df[['Teacher Model', 'Student Model Pre-Trained', 'Student Model Fine-Tuned',
             'Student Model Linear Fine-Tuned']].rename(columns={
        'Student Model Pre-Trained': 'Student Model\nPre-Trained',
        'Student Model Fine-Tuned': 'Student Model\nFine-Tuned',
        'Student Model Linear Fine-Tuned': 'Student Model\nLinear Fine-Tuned'
    }).transpose().plot(kind='bar', capsize=5, ax=plt.gca())

    avg_values = df.values

    # Rotate x-axis labels for better visibility
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    # Add legend
    ax.legend(title=type, bbox_to_anchor=(1, 1), loc='upper left', title_fontsize=20, fontsize=20)

    # Set title and axis labels
    plt.title(f"{dataset_name.replace('_processed', '')} Dataset Experiment Performance", fontsize=25)
    plt.xlabel('Experiments', fontsize=20)
    plt.ylabel('F1 Weighted', fontsize=20)

    # Increase font size for tick labels
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)

    # Ensure tight layout
    plt.tight_layout()

    # Show results values on top of each bar
    for p in ax.patches:
        ax.annotate(format(p.get_height(), '.2f'),
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center',
                    xytext=(0, 10),
                    textcoords='offset points',
                    fontsize=20)

    # Create the results folder if it does not exist
    working_directory = os.path.join(working_directory, experiment_config, 'results', 'plot')
    os.makedirs(working_directory, exist_ok=True)

    # Save and show the plot
    plt.savefig(os.path.join(working_directory, f'{dataset_name} Experiment Performance.png'))
    plt.show()

    """
    plt.figure(figsize=(20, 12))

    df.set_index('Target Dataset', inplace=True)
    ax = df[['Teacher Model', 'Student Model Pre-Trained', 'Student Model Fine-Tuned',
             'Student Model Linear Fine-Tuned']].transpose().plot(kind='bar', capsize=5, ax=plt.gca())
    avg_values = df.values
    # Rotate x-axis labels for better visibility
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    
    # Set Experiments Name as index
    df.set_index('Experiments Name', inplace=True)
    # Create a figure and axis for the bar chart
    plt.figure(figsize=(20, 12))
    #ax = df.mean().plot(kind='bar', yerr=df.std(), capsize=5, color='skyblue')
    ax = df.mean().plot(kind='bar', capsize=5, color='skyblue')
    avg_values = df.mean().values
    # Rotate x-axis labels for better visibility
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

    # Map dataset names to colors
    color_map = {
        'Pamap2': 'orange',
        'RealWorld': 'red',
        'ActiVAtE': 'green'
    }
    # Plotting data points for each experiment value
    for i, row in df.iterrows():
        color = color_map.get(row[type].replace('_processed', ''), 'gray')  # Default color is gray if not found in color_map
        if type == 'Source Dataset':
            x_values = range(1, len(row) - 1)  # Adjust x-coordinates to start from the second bar and end at the last bar
        else:
            x_values = range(len(row) - 1)  # Use all bars
        plt.scatter(x_values, row[x_values], label=row[type].replace('_processed', ''), color=color)

        for j, txt in enumerate(row[:-1]):
            plt.annotate(f"{row[x_values[j]]:.2f}", (x_values[j], row[x_values[j]]), xytext=(0, 5), color=color,
                         fontsize=20, textcoords='offset points', ha='center', va='bottom')

            if type == 'Source Dataset':
                x_values = range(len(row) - 1)

            plt.annotate(f"{avg_values[j]:.2f}", (x_values[j], avg_values[j]), fontsize=20,
                         color="skyblue", ha='center', va='bottom')


    
    # Add legend
    ax.legend(title=type, bbox_to_anchor=(1, 1), loc='upper left')
    plt.title(f"{dataset_name.replace('_processed', '')} Dataset Experiment Performance")
    plt.xlabel('Experiments')
    plt.ylabel('F1 Weighted')
    plt.tight_layout()

    # Create the results folder in run  if the does not exist
    working_directory = os.path.join(working_directory, experiment_config, 'results', 'plot')
    os.makedirs(working_directory, exist_ok=True)

    plt.show()
    plt.savefig(f'{working_directory}\{dataset_name} Experiment Performance')
    plt.show()
    """

def target_or_source(df, unlabelled_df, dataset_name, dataset_type, working_directory, experiment_config,
                     supervised_df=pd.DataFrame()):

    dataset_name = dataset_name.replace('_processed', '')

    if df[df['Experiments Name'].str.contains(dataset_name)].empty:
        return 0

    if "source" in dataset_type:
        # select the dataset that contain source dataset
        df = df[df['Experiments Name'].str.contains(f"{dataset_type} {dataset_name}")].reset_index(drop=True)

        # Assuming 'Target Dataset' is the column containing target dataset names
        df.loc[:, 'Target Dataset'] = df['Experiments Name'].str.extract(r'target (\w+)')

        plot_results(df=df, dataset_name=f"Source {dataset_name}", type="Target Dataset",
                     working_directory=working_directory, experiment_config=experiment_config)

    elif "target" in dataset_type:

        source = df[df['Experiments Name'].str.contains(f"source {dataset_name}")].reset_index(drop=True)
        target = unlabelled_df[unlabelled_df['Experiments Name'].str.contains(f"{dataset_type} {dataset_name}")]. \
            reset_index(drop=True)

        # Assuming 'Source Dataset' is the column containing source dataset names
        # df.loc[:, 'Source Dataset'] = df['Experiments Name'].str.extract(r'source (\w+)')
        if supervised_df.empty:
            target.insert(1, "Supervised", 0)
            for i in source["Experiments Name"]:
                target.loc[target['Experiments Name'].str.contains(re.search(r'target (\w+)', i).group(1)),
                           "Supervised"] = \
                    source.loc[source['Experiments Name'].str.contains(re.search(r'target (\w+)', i).group(1)),
                               "Teacher_Train"]

        else:
            target.insert(1, "Supervised Model", supervised_df[supervised_df['Experiments Name'].str. \
                contains(dataset_name)]['Supervised Model'].mean())

        df = target.copy()
        df.loc[:, 'Source Dataset'] = df['Experiments Name'].str.extract(r'source (\w+)')

        plot_results(df=df, dataset_name=f"Target {dataset_name}", type="Source Dataset",
                     working_directory=working_directory, experiment_config=experiment_config)


def read_txt_and_convert_to_dataframe(file_path, labelled_dataset_name, unlabelled_dataset_name):
    # Read the content of the file
    with open(file_path) as f:
        data = f.read()
        # print(f.read(), "\n")
        # print(data)

    # Remove unnecessary characters and fix formatting
    cleaned_content = data.replace("array", "").replace(", dtype=int64", "")

    # Convert the string to a list of dictionaries using ast.literal_eval
    list_of_dicts = ast.literal_eval(cleaned_content)

    # Now, list_of_dicts contains the data as a list of dictionaries
    # print(list_of_dicts)

    # Extract 'F1 Weighted' for all 'tag'
    f1_weighted_values = {entry['tag']: entry['eval_results']['F1 Weighted'] for entry in list_of_dicts}

    # Convert to DataFrame and transpose for proper formatting
    df = pd.DataFrame(f1_weighted_values, index=[0]).reset_index(drop=True)
    if unlabelled_dataset_name is None:
        df.insert(0, "Experiments Name", f"supervised {labelled_dataset_name}")
    else:
        df.insert(0, "Experiments Name", f"source {labelled_dataset_name} target {unlabelled_dataset_name}")

    return df


def load_self_har_result_as_pd(datasets, working_directory, experiment_config):
    # Create an empty DataFrame to store the results
    results_df = pd.DataFrame()
    unlabelled_results_df = pd.DataFrame()

    for labelled_dataset_name in datasets:
        for unlabelled_dataset_name in datasets:
            if labelled_dataset_name != unlabelled_dataset_name:
                print(f"\n Source {labelled_dataset_name} target {unlabelled_dataset_name}")
                folder_path = os.path.join(working_directory, experiment_config,
                                           f"source {labelled_dataset_name} target {unlabelled_dataset_name}")

                # Check if the folder exists
                if os.path.exists(folder_path):
                    # Iterate through files in the folder
                    for file_name in os.listdir(folder_path):
                        if file_name.endswith(".txt"):
                            file_path = os.path.join(folder_path, file_name)
                            print(file_path)

                            # Check if the f1 score is for the unlabelled dataset
                            if 'unlabelled' in file_path:
                                # Read the text file and set it to dataframe
                                unlabelled_df = read_txt_and_convert_to_dataframe(file_path, labelled_dataset_name,
                                                                                  unlabelled_dataset_name)

                                # Append to the results DataFrame
                                unlabelled_results_df = pd.concat([unlabelled_results_df, unlabelled_df],
                                                                  ignore_index=True)

                            else:
                                # Read the text file and set it to dataframe
                                df = read_txt_and_convert_to_dataframe(file_path, labelled_dataset_name,
                                                                       unlabelled_dataset_name)

                                # Append to the results DataFrame
                                results_df = pd.concat([results_df, df], ignore_index=True)

    results_df['Experiments Name'] = results_df['Experiments Name'].str.replace('_processed', '')
    results_df = results_df.rename(columns={
        'Teacher_Train': 'Teacher Model',
        'Self_HAR_Pre_Train': 'Student Model Pre-Trained',
        'Student_Fine_Tune': 'Student Model Fine-Tuned',
        'Student_Linear_Eval': 'Student Model Linear Fine-Tuned'
    })

    unlabelled_results_df['Experiments Name'] = unlabelled_results_df['Experiments Name'].str.replace('_processed', '')
    unlabelled_results_df = unlabelled_results_df.rename(columns={
        'Teacher_Train': 'Teacher Model',
        'Self_HAR_Pre_Train': 'Student Model Pre-Trained',
        'Student_Fine_Tune': 'Student Model Fine-Tuned',
        'Student_Linear_Eval': 'Student Model Linear Fine-Tuned'
    })

    return results_df, unlabelled_results_df


def load_supervised_result_as_pd(datasets, working_directory, experiment_config):
    # folder_path_supervised = os.path.join(working_directory, 'supervised', f"{labelled_dataset_name}")

    results_df = pd.DataFrame()

    for labelled_dataset_name in datasets:
        i = 0
        folder_path = os.path.join(working_directory, experiment_config, f"{labelled_dataset_name}")
        if os.path.exists(folder_path):
            print(f"Labelled dataset {labelled_dataset_name}")
            for file_name in os.listdir(folder_path):
                if file_name.endswith(".txt"):
                    file_path = os.path.join(folder_path, file_name)
                    print(file_path)
                    df = read_txt_and_convert_to_dataframe(file_path,
                                                           labelled_dataset_name=f"{labelled_dataset_name}_user{i}",
                                                           unlabelled_dataset_name=None)

                    results_df = pd.concat([results_df, df], ignore_index=True)

                    i += 1
    results_df['Experiments Name'] = results_df['Experiments Name'].str.replace('_processed', '')
    results_df = results_df.rename(columns={'Training': 'Supervised Model'})

    return results_df


def save_result(working_directory, experiment_config, df, dtype='labelled'):
    # Create the results folder in run  if the does not exist
    working_directory = os.path.join(working_directory, experiment_config, "results")
    os.makedirs(working_directory, exist_ok=True)

    # Save the results to a CSV file
    dataset_path = f'{working_directory}\\f1_weighted_results_{dtype}_dataset.csv'
    df.to_csv(dataset_path, index=False)
    print(f"\n{dtype} dataset f1 scare is saved on {dataset_path}")


if __name__ == "__main__":

    # List of dataset names
    datasets = ["RealWorld_processed", "Phone_hhar_processed", "motionsense_processed", "Pamap2_processed",
                "Watch_hhar_processed"]

    datasets = ["Pamap2_processed", "RealWorld_processed", "mhealth_processed"]

    # Folder and experiment
    working_directory = "run"

    #experiment_config = "supervised"
    #supervised_df = load_supervised_result_as_pd(datasets, working_directory, experiment_config)
    #save_result(working_directory, experiment_config, supervised_df, dtype='labelled')

    experiment_config = "self_har"
    results_df, unlabelled_results_df = load_self_har_result_as_pd(datasets, working_directory, experiment_config)
    save_result(working_directory, experiment_config, results_df, dtype='labelled')
    save_result(working_directory, experiment_config, unlabelled_results_df, dtype='unlabelled')

    # Plot the experiments performance for all dataset
    for dataset in datasets:
        # Plot the experiments' performance for source all dataset
        target_or_source(results_df, unlabelled_results_df, dataset, dataset_type="source",
                         working_directory=working_directory, experiment_config=experiment_config)

        # Plot the experiments' performance for target all dataset
        target_or_source(results_df, unlabelled_results_df, dataset, dataset_type="target",
                         working_directory=working_directory, supervised_df=supervised_df,
                         experiment_config=experiment_config)

        # add the plot for target
    print("END")
