from run_self_har import main
import self_har_utilities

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

# if __name__ == "__main__":
def main_multi_exp(activity_mapping=None, datasets=None, experiment_config=None,
                   leave_one_subject_out_cross_validation=None):
    # Mapping of original activity names to the standard names
    # 1) activity mapping
    if activity_mapping is None:
        activity_mapping = {
        'sitting': 'sitting',
        'Sitting and relaxing': 'sitting',
        'sit': 'sitting',
        'standing': 'standing',
        'Standing still': 'standing',
        'std': 'standing',
        'stand': 'standing',
        'lying': 'lying',
        'Lying down': 'lying',
        'running': 'running',
        'jog': 'running',
        'Jogging': 'running',
        'Running': 'running',
        # 'jumping': 'jumping',
        # 'rope jumping': 'jumping',
        'walking': 'walking',
        'Walking': 'walking',
        'walk': 'walking',
        'wlk': 'walking',
        # 'ascending stairs': 'stairs up',
        # 'climbingup': 'stairs up',
        # 'stairsup': 'stairs up',
        # 'Climbing stairs': 'stairs up',
        # 'walking upstairs': 'stairs up',
        # 'ups': 'stairs up',
        # 'descending stairs': 'stairs down',
        # 'climbingdown': 'stairs down',
        # 'stairsdown': 'stairs down',
        # 'walking downstairs': 'stairs down',
        # 'dws': 'stairs down'
    }
    """
    # Mapping of original activity names to the standard names
    activity_mapping = {
        'sitting': 'sitting',
        'Sitting and relaxing': 'sitting',
'walking': 'walking',
        'Walking': 'walking',
        'lying': 'lying',
        'Lying down': 'lying',
        'running': 'running',
        'Running': 'running',
    }
    """

    # 2) datasets
    if datasets is None:
        # Datasets for this experiment
        # datasets = ["Pamap2_processed", "RealWorld_processed", "Watch_hhar_processed",
        #            "Phone_hhar_processed", "motionsense_processed", "mhealth_processed"]
    
        # datasets = ["Pamap2_processed", "motionsense_processed", "RealWorld_processed"]
        # datasets = ["RealWorld_processed", "Pamap2_processed"]
        # datasets = ["mhealth_processed","Pamap2_processed"]
        datasets = ["mhealth_processed", "Pamap2_processed", "RealWorld_processed"]
        # datasets = ["mhealth_hand_processed", "mhealth_leg_processed"]

    # Set the frequency and seconds which will be used for window size
    freq = 50
    sec = 3

    # Initialization of the test_subject_number and har_users
    har_users = ["s1", "s2"]
    test_subject_number = 0

    # Experiment's configurations
    if leave_one_subject_out_cross_validation is None:
        leave_one_subject_out_cross_validation = False

    # 3) experiment config
    if experiment_config is None:
        # experiment_config = "self_har"
        # experiment_config = "fully_supervised"
        #experiment_config = "self_har_selection_method"
        # experiment_config = "self_har_ssm_teacher"
        # experiment_config = "self_har_ssm_loop_consistency"
        # experiment_config = "self_har_ssm_loop_probability"
        experiment_config = "self_har_ssm_loop_testing_consistency"
        # experiment_config = "self_har_big_data"
        # experiment_config = "self_har_ssm_loop"
        # experiment_config = "self_har_ssm"
        # experiment_config = "plot_ssm"
        #experiment_config = "self_har_ssm_comb"
        # experiment_config = "hp_tuning_temp_self_har_ssm_loop_testing_consistency"
        # experiment_config = "hp_tuning_temp_self_har_ssm_loop_consistency"
        # experiment_config = "hp_tuning_temp_self_har_ssm_loop_probability"
        # experiment_config = "hp_tuning_temp_self_har_ssm_loop_combined"
        # experiment_config = "self_har_ssm_loop_combined"
        # experiment_config = "bast_hp_combined"
        # experiment_config = "bast_hp_probability1"
        # experiment_config = "bast_hp_consistency1"
        # experiment_config = "bast_hp_testing_consistency1"
        # experiment_config = "supervised"
        # experiment_config = "self_har_coefficient_for_augmentation_loss"

    # Example: Generate 10 diverse seeds
    seeds = [self_har_utilities.generate_seed(f"experiment_seed_{i}") for i in range(5)]

    for seed in seeds:
        print(f"Running experiment with seed: {seed}")
        for labelled_dataset_path in datasets:
            # if labelled_dataset_path == "Pamap2_processed" or labelled_dataset_path == "RealWorld_processed":
            #    continue

            for unlabelled_dataset_path in datasets:
                # if labelled_dataset_path != "ActiVAtE_processed" and unlabelled_dataset_path != "ActiVAtE_processed":
                #    continue

                # Self_har training
                if labelled_dataset_path != unlabelled_dataset_path and (experiment_config == "self_har"
                                                                         or experiment_config == "self_har_selection_method"
                                                                         or experiment_config == "self_har_ssm"
                                                                         or experiment_config == "self_har_big_data"
                                                                         or experiment_config =="self_har_ssm_teacher"
                                                                         or experiment_config =="self_har_ssm_loop"
                                                                         or experiment_config =="self_har_ssm_loop_consistency"
                                                                         or experiment_config =="self_har_ssm_loop_probability"
                                                                         or experiment_config =="self_har_ssm_loop_testing_consistency"
                                                                         or "consistency" in experiment_config
                                                                         or "probability" in experiment_config
                                                                         or "testing_consistency" in experiment_config
                                                                         or "combined" in experiment_config
                                                                         or experiment_config =="self_har_ssm_comb"
                                                                         or experiment_config == "self_har_coefficient_for_augmentation_loss"
                                                                         or experiment_config == "fully_supervised"
                                                                         or experiment_config == "plot_ssm"
                ):

                    main(config=experiment_config, labelled_dataset_path=labelled_dataset_path,
                         unlabelled_dataset_path=unlabelled_dataset_path, window_size=sec * freq,
                         max_unlabelled_windows=40000000,  # max_unlabelled_windows=None,
                         leave_one_subject_out_cross_validation=leave_one_subject_out_cross_validation,
                         test_subject_number=test_subject_number, activity_mapping=activity_mapping,
                         eval_on_unlabeled_dataset=True, seed=seed)

                # Supervised learning training
                while (test_subject_number < len(har_users) and experiment_config == "supervised" and
                       labelled_dataset_path != unlabelled_dataset_path):
                    har_users = main(config=experiment_config, labelled_dataset_path=labelled_dataset_path,
                                     unlabelled_dataset_path=unlabelled_dataset_path, window_size=sec * freq,
                                     max_unlabelled_windows=40000000, # max_unlabelled_windows=None,
                                     leave_one_subject_out_cross_validation=leave_one_subject_out_cross_validation,
                                     test_subject_number=test_subject_number, activity_mapping=activity_mapping,
                                     eval_on_unlabeled_dataset=True, seed=seed)


                    if leave_one_subject_out_cross_validation:
                        # Select the next test subject
                        test_subject_number += 1
                    else:
                        # If not stop the loop and jump to next experiment
                        har_users = ["s1", "s2"]
                        break

                # Reset the test_subject_number
                test_subject_number = 0


    print("END\n")

if __name__ == "__main__":
    main_multi_exp()