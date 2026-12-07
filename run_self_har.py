import os
import gc
import datetime
import time
import json
import distutils.util
import pprint

from functools import reduce
import numpy as np
import scipy.constants
import sklearn

import self_har_models
import self_har_utilities
import self_har_trainers
import transformations
import samples_selection
from visualization.visualization import (plot_performance_vs_samples_of_consistency_over_time,
                                         plot_performance_vs_selection, plot_performance_vs_top_k_selected_per_class)
from self_har_utilities import (get_config_default_value_if_none, get_parser, prepare_dataset,
                                generate_unlabelled_datasets_variations, load_unlabelled_dataset,
                                convert_experiment_configs)

# import MlpMixer

import torch
import torch.optim as optim
from torch.optim import lr_scheduler
from torchsummary import summary
import warnings
import mixer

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

LOGS_SUB_DIRECTORY = 'logs'
MODELS_SUB_DIRECTORY = 'models'


def _speedup_enabled(speedup_variant, name):
    try:
        return name in self_har_trainers.resolve_training_speedups(speedup_variant)
    except Exception:
        return False


def _atomic_write_json(path, data):
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=4)
    os.replace(tmp_path, path)


def _load_resume_state(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as exc:
        print(f"WARNING: failed to load resume state {path}: {exc}")
        return None


def _save_resume_state(path, state):
    _atomic_write_json(path, convert_experiment_configs(state))


# if __name__ == '__main__':
def main(config="self_har", labelled_dataset_path="Pamap2_processed", unlabelled_dataset_path="Phone_hhar_processed",
         window_size=400, max_unlabelled_windows=40000, leave_one_subject_out_cross_validation=False,
         test_subject_number=0, activity_mapping={}, eval_on_unlabeled_dataset=True, seed=42, working_directory=None,
         mc_dropout_rate=None, mc_num_passes=None, diagnostics_dir=None, sensitivity_run_id=None,
         diagnostics_log_path=None, profiler=None, profile_epochs=None, speedup_variant=None,
         stop_after_experiment=None, detail_profile=False, deep_profile=False,
         profile_detail_batches="first,middle,last", deep_profile_rounds="0,1",
         isolated_backward_diagnostics=False):
    warnings.filterwarnings("ignore")
    self_har_models.set_random_seed(seed)
    use_stacked_transform_heads = (
        _speedup_enabled(speedup_variant, "stacked_heads")
        or _speedup_enabled(speedup_variant, "stacked_heads_from_moduledict_copy")
    )
    run_start_time = time.perf_counter()

    # Get the experiment argument
    parser = get_parser(config=config,
                        labelled_dataset_path=labelled_dataset_path,
                        unlabelled_dataset_path=unlabelled_dataset_path,
                        window_size=window_size,
                        max_unlabelled_windows=max_unlabelled_windows
                        )
    args = parser.parse_args()

    # Get this experiment argument
    current_time_string = f"{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}_seed{seed}"
    if working_directory is None:
        working_directory = args.working_directory
    verbose = args.verbose
    use_tensor_board_logging = args.use_tensor_board_logging
    window_size = args.window_size

    # Create file named run if does not exist
    os.makedirs(working_directory, exist_ok=True)

    diagnostics_context = None
    if diagnostics_dir is not None:
        from mc_sensitivity_test import sensitivity_io
        diagnostics_context = {
            "run_id": sensitivity_run_id or current_time_string,
            "source": labelled_dataset_path.replace("_processed", ""),
            "target": unlabelled_dataset_path.replace("_processed", ""),
            "seed": seed,
            "mc_dropout_rate": 0.5 if mc_dropout_rate is None else mc_dropout_rate,
            "mc_num_passes": 100 if mc_num_passes is None else mc_num_passes,
            "run_dir": diagnostics_dir,
            "working_directory": working_directory,
            "log_path": diagnostics_log_path or "",
            "speedup_variant": speedup_variant,
            "detail_profile": bool(detail_profile),
            "deep_profile": bool(deep_profile),
            "profile_detail_batches": profile_detail_batches,
            "deep_profile_rounds": deep_profile_rounds,
            "isolated_backward_diagnostics": bool(isolated_backward_diagnostics),
            "totals": {"training": 0.0, "validation": 0.0, "mc_scoring": 0.0, "evaluation": 0.0, "runtime": 0.0},
        }
        sensitivity_io.ensure_run_dirs(diagnostics_dir)
        if profiler is not None:
            diagnostics_context["profiler"] = profiler

    def sync_cuda():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    # Create file named by the experiment config if does not exist
    working_directory = os.path.join(working_directory, f"{config}")
    os.makedirs(working_directory, exist_ok=True)

    # Create file named by the labelled and unlabeled dataset if does not exist
    if unlabelled_dataset_path == None:
        working_directory = os.path.join(working_directory, f"{labelled_dataset_path}")
    else:
        working_directory = os.path.join(working_directory,
                                         f'source {labelled_dataset_path.replace("_processed", "")} target'
                                         f' {unlabelled_dataset_path.replace("_processed", "")}')

    os.makedirs(working_directory, exist_ok=True)
    if diagnostics_context is not None:
        diagnostics_context["working_directory"] = working_directory

    fold_suffix = f"_fold{test_subject_number}" if leave_one_subject_out_cross_validation else ""
    resume_state_path = os.path.join(working_directory, f"resume_state_seed{seed}{fold_suffix}.json")
    resume_state = _load_resume_state(resume_state_path)
    completed_resume_rounds = set()
    if resume_state is not None:
        current_time_string = resume_state.get("current_time_string", current_time_string)
        completed_resume_rounds = set(int(v) for v in resume_state.get("completed_rounds", []))
        if verbose > 0:
            print(
                f"Loaded resume state from {resume_state_path}; "
                f"completed rounds: {sorted(completed_resume_rounds)}"
            )

    if use_tensor_board_logging:
        # Create logs folder
        logs_directory = os.path.join(working_directory, LOGS_SUB_DIRECTORY)
        os.makedirs(logs_directory, exist_ok=True)

    # Create model folder
    models_directory = os.path.join(working_directory, MODELS_SUB_DIRECTORY)
    os.makedirs(models_directory, exist_ok=True)

    # Vector of data augmentation
    transform_funcs_vectorized = [
        transformations.noise_transform_vectorized,
        transformations.scaling_transform_vectorized,
        transformations.rotation_transform_vectorized,
        transformations.negate_transform_vectorized,
        transformations.time_flip_transform_vectorized,
        transformations.time_segment_permutation_transform_improved,
        transformations.time_warp_transform_low_cost,
        transformations.channel_shuffle_transform_vectorized
    ]
    transform_funcs_names = ['noised', 'scaled', 'rotated', 'negated', 'time_flipped', 'permuted', 'time_warped',
                             'channel_shuffled']

    prepared_datasets = {}
    labelled_repeat = 1  # TODO: improve flexibility transformation_multiple

    # Split the dataset into training and testing sets
    def get_fixed_split_users(har_users, leave_one_subject_out_cross_validation=leave_one_subject_out_cross_validation,
                              test_subject_number=test_subject_number):  # TODO: improve flexibility

        # Leave one subject out cross validation
        if leave_one_subject_out_cross_validation:
            test_users = har_users[test_subject_number]
            # The remaining users are training user
            train_users = [u for u in har_users if u != test_users]

        # Train test split, pick every 5th user for the test set
        else:
            test_users = har_users[1::5]
            # The remaining users are training user
            train_users = [u for u in har_users if all(u != test_user for test_user in test_users)]

        return (train_users, test_users)

    # Prepare the labelled dataset
    if profiler is not None:
        profiler.sync_cuda()
        _profile_start = time.perf_counter()
    prepared_datasets['labelled'] = prepare_dataset(args.labelled_dataset_path,
                                                    window_size,
                                                    get_fixed_split_users,
                                                    validation_split_proportion=0.1,
                                                    verbose=verbose,
                                                    activity_mapping=activity_mapping
                                                    )
    if profiler is not None:
        profiler.sync_cuda()
        profiler.add_event("source_dataset_preparation", time.perf_counter() - _profile_start)
    input_shape = prepared_datasets['labelled']['input_shape']  # (window_size, 3)
    output_shape = prepared_datasets['labelled']['output_shape']

    # Prepare the unlabelled dataset
    if 'unlabelled' not in prepared_datasets and eval_on_unlabeled_dataset:
        if profiler is not None:
            profiler.sync_cuda()
            _profile_start = time.perf_counter()
        prepared_datasets = load_unlabelled_dataset(prepared_datasets,
                                                    args.unlabelled_dataset_path,
                                                    window_size,
                                                    labelled_repeat,
                                                    max_unlabelled_windows=args.max_unlabelled_windows,
                                                    verbose=verbose,
                                                    activity_mapping=activity_mapping
                                                    )
        if profiler is not None:
            profiler.sync_cuda()
            profiler.add_event("target_dataset_preparation", time.perf_counter() - _profile_start)

    # Read the experiment configurations for json file
    with open(args.config, 'r') as f:
        config_file = json.load(f)
        file_tag = config_file['tag']
        experiment_configs = config_file['experiment_configs']
    experiment_configs_val = [config.copy() for config in experiment_configs]
    experiment_configs_unlabelled = [config.copy() for config in experiment_configs]

    for config in experiment_configs:
        config['label_map'] = prepared_datasets['labelled']['label_map']

    # Read the unlabelled dataset experiment configurations for json file
    if eval_on_unlabeled_dataset:
        with open(args.config, 'r') as f:
            config_file_unlabelled = json.load(f)
            file_tag_unlabelled = config_file_unlabelled['tag']
            experiment_configs_unlabelled = config_file_unlabelled['experiment_configs']

        # for config in experiment_configs_unlabelled:
        #    config['label_map'] = prepared_datasets['unlabelled']['label_map']
        with open(args.config, 'r') as f:
            config_file_val = json.load(f)
            file_tag_unlabelled = config_file_val['tag']
            experiment_configs_val = config_file_val['experiment_configs']

    if resume_state is not None:
        experiment_configs = resume_state.get("experiment_configs", experiment_configs)
        experiment_configs_val = resume_state.get("experiment_configs_val", experiment_configs_val)
        if eval_on_unlabeled_dataset:
            experiment_configs_unlabelled = resume_state.get(
                "experiment_configs_unlabelled", experiment_configs_unlabelled
            )

    # Print the experiment settings
    if verbose > 0:
        print("Experiment Settings:")
        for i, config in enumerate(experiment_configs):
            print(f"Experiment {i}:")
            print(config)
            print("------------")
        # time.sleep(5)

    def persist_resume_state(completed_round):
        completed_resume_rounds.add(int(completed_round))
        _save_resume_state(resume_state_path, {
            "current_time_string": current_time_string,
            "file_tag": file_tag,
            "config_name": args.config,
            "labelled_dataset_path": labelled_dataset_path,
            "unlabelled_dataset_path": unlabelled_dataset_path,
            "seed": seed,
            "working_directory": working_directory,
            "completed_rounds": sorted(completed_resume_rounds),
            "experiment_configs": experiment_configs,
            "experiment_configs_val": experiment_configs_val,
            "experiment_configs_unlabelled": experiment_configs_unlabelled,
        })

    # Iterate over the experiment configurations
    for i, experiment_config in enumerate(experiment_configs):
        if stop_after_experiment is not None and i > stop_after_experiment:
            break
        if i in completed_resume_rounds:
            if verbose > 0:
                print(f"Skipping Experiment {i}; already completed in resume state.")
            continue

        experiment_config_val = experiment_config.copy()
        if eval_on_unlabeled_dataset:
            experiment_config_unlabelled = experiment_config.copy()
        if mc_dropout_rate is not None:
            experiment_config["mc_dropout_rate"] = mc_dropout_rate
            experiment_config_val["mc_dropout_rate"] = mc_dropout_rate
            if eval_on_unlabeled_dataset:
                experiment_config_unlabelled["mc_dropout_rate"] = mc_dropout_rate
        if mc_num_passes is not None:
            experiment_config["mc_num_passes"] = mc_num_passes
            experiment_config_val["mc_num_passes"] = mc_num_passes
            if eval_on_unlabeled_dataset:
                experiment_config_unlabelled["mc_num_passes"] = mc_num_passes

        # Print the configurations of the current experiment
        if verbose > 0:
            print("---------------------")
            print(f"Starting Experiment {i}: {experiment_config}")
            print("---------------------")
            # time.sleep(5)

        # Clean the memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Set the pseudo labels selection method and their visualization
        consistency_evaluation = get_config_default_value_if_none(experiment_config, 'consistency_evaluation')
        testing_consistency_evaluation = get_config_default_value_if_none(experiment_config, 'testing_consistency_evaluation')
        probability_evaluation = get_config_default_value_if_none(experiment_config, 'probability_evaluation')
        consistency_over_time_evaluation = get_config_default_value_if_none(experiment_config,
                                                                            'consistency_over_time_evaluation')
        visualization = get_config_default_value_if_none(experiment_config, 'visualization')
        consistency_filter_steps = get_config_default_value_if_none(experiment_config, 'consistency_filter_steps')
        selection_method = get_config_default_value_if_none(experiment_config, 'selection_method')
        generate_pseudo_labels = get_config_default_value_if_none(experiment_config, 'generate_pseudo_labels')
        coefficient_for_augmentation_loss = get_config_default_value_if_none(experiment_config,
                                                                             'coefficient_for_augmentation_loss')
        step = get_config_default_value_if_none(experiment_config, 'step')
        weight_decay = get_config_default_value_if_none(experiment_config, 'weight_decay')

        # Set the experiment_type to default value if it was none
        experiment_type = get_config_default_value_if_none(experiment_config, 'type')
        if experiment_type == 'none':
            continue

        # Set the previous_config to none if there is no previous_config_offset otherwise set it to the previous one
        if get_config_default_value_if_none(experiment_config, 'previous_config_offset') == 0:
            previous_config = None
        else:
            previous_config = experiment_configs[i - experiment_config['previous_config_offset']]
            # if verbose > 0:
            #     print("Previous config", previous_config)

        if get_config_default_value_if_none(experiment_config, 'previous_config') != 'none':
            previous_config = experiment_configs[experiment_config['previous_config']]

        # Set the tag for based on the current time, sample_configs, and experiment_config's tag
        tag = f"{current_time_string}_{file_tag}_{get_config_default_value_if_none(experiment_config, 'tag')}"
        experiment_config["tag"] = tag
        if diagnostics_context is not None:
            diagnostics_context.update({
                "round": i,
                "config_index": i,
                "data_percentage": experiment_config.get("data_percentage"),
                "class_names": list(prepared_datasets["labelled"]["label_map"].keys()),
            })
            round_start_time = time.perf_counter()
            round_training_start_total = diagnostics_context["totals"].get("training", 0.0)
            round_validation_start_total = diagnostics_context["totals"].get("validation", 0.0)
            round_mc_start_total = diagnostics_context["totals"].get("mc_scoring", 0.0)

        # For the eval_har experiment
        if experiment_type == 'eval_har':

            if previous_config is None or get_config_default_value_if_none(previous_config, 'trained_model_path',
                                                                           set_value=False) == '':
                print("ERROR Evaluation model does not exist")
                continue

            if get_config_default_value_if_none(previous_config, 'trained_model_type') == 'har_model':
                # previous_model = torch.load(previous_config['trained_model_path'])
                if profiler is not None:
                    profiler.sync_cuda()
                    _profile_start = time.perf_counter()
                previous_model = self_har_utilities.initialize_and_load_model(previous_config['trained_model_path'],
                                                                              previous_config['type'],
                                                                              output_shape, input_shape, optimizer_type,
                                                                              transform_funcs_names,
                                                                              use_stacked_transform_heads)
                if profiler is not None:
                    profiler.sync_cuda()
                    profiler.add_event("model_load", time.perf_counter() - _profile_start, round_index=i)

                model = previous_model
            elif get_config_default_value_if_none(previous_config, 'trained_model_type') == 'transform_with_har_model':
                # previous_model = torch.load(previous_config['trained_model_path'])
                if profiler is not None:
                    profiler.sync_cuda()
                    _profile_start = time.perf_counter()
                previous_model = self_har_utilities.initialize_and_load_model(previous_config['trained_model_path'],
                                                                              previous_config['type'],
                                                                              output_shape, input_shape, optimizer_type,
                                                                              transform_funcs_names,
                                                                              use_stacked_transform_heads)
                if profiler is not None:
                    profiler.sync_cuda()
                    profiler.add_event("model_load", time.perf_counter() - _profile_start, round_index=i)

                model = self_har_models.extract_har_model(previous_model, optimizer=optimizer, model_name=tag)

            pred = self_har_trainers.torch_model_predict(model, prepared_datasets['labelled']['test'], batch_size,
                                                         shuffle=False)
            eval_results = self_har_utilities.evaluate_model_simple(pred, prepared_datasets['labelled']['test'][1])

            pred_val = self_har_trainers.torch_model_predict(model, prepared_datasets['labelled']['val'], batch_size,
                                                             shuffle=False)

            # Evaluation based on the ground truth label
            eval_results_val = self_har_utilities.evaluate_model_simple(pred_val,
                                                                        prepared_datasets['labelled']['val'][1])

            if eval_on_unlabeled_dataset:
                unlabelled_pred = self_har_trainers.torch_model_predict(model, prepared_datasets['unlabelled']['train'],
                                                                        batch_size, shuffle=False)
                eval_results_unlabelled = self_har_utilities.evaluate_model_simple(unlabelled_pred,
                                                                                   prepared_datasets['unlabelled']
                                                                                   ['train'][1]
                                                                                   )
            if verbose > 0:
                print(eval_results)
            experiment_config['eval_results'] = eval_results
            experiment_config_val['eval_results'] = eval_results_val
            experiment_configs_val[i] = experiment_config_val
            if eval_on_unlabeled_dataset:
                experiment_config_unlabelled['eval_results_unlabelled'] = eval_results_unlabelled
                experiment_configs_unlabelled[i] = experiment_config_unlabelled

            # Perform evaluation using consistency-based criteria
            if consistency_evaluation and False:
                samples_selection.evaluation_using_consistency(
                    working_directory, tag, experiment_type, best_har_model, prepared_datasets, pred_th=0.9, cons_th=1)
            persist_resume_state(i)
            continue

        # Set the experiment configuration from the experiment_config
        initial_learning_rate = get_config_default_value_if_none(experiment_config, 'initial_learning_rate')
        epochs = get_config_default_value_if_none(experiment_config, 'epochs')
        if profile_epochs is not None:
            epochs = profile_epochs
            experiment_config["epochs"] = profile_epochs
        batch_size = get_config_default_value_if_none(experiment_config, 'batch_size')
        optimizer_type = get_config_default_value_if_none(experiment_config, 'optimizer')
        optimizer = self_har_utilities.optimizer_selection(optimizer_type)

        # Fot the transform_train experiment (Teacher model pre-training)
        if experiment_type == 'transform_train':
            if 'unlabelled' not in prepared_datasets:  # Load the unlabelled dataset
                prepared_datasets = load_unlabelled_dataset(prepared_datasets,
                                                            args.unlabelled_dataset_path,
                                                            window_size,
                                                            labelled_repeat,
                                                            max_unlabelled_windows=args.max_unlabelled_windows,
                                                            verbose=verbose,
                                                            activity_mapping=activity_mapping
                                                            )
            # Create a core model if it does not exist
            if previous_config is None or get_config_default_value_if_none(previous_config, 'trained_model_path',
                                                                           set_value=False) == '':
                if verbose > 0:
                    print("Creating new model...")

                # core_model = MlpMixer.create_MLPMixer_core_model(image_size=28, patch_size=128, num_classes=10, channel_dim=128, depth=4, token_dim=64)
                """
                core_model = MlpMixer.create_mlp_mixer_core_model(input_shape=input_shape, num_classes=output_shape,
                                                                  patch_size=input_shape[1], num_tokens=input_shape[0],
                                                                  embedding_dim=input_shape[0], depth=5, dropout=0.1,
                                                                  token_dim=input_shape[0], channel_dim=input_shape[0])
                """
                core_model = self_har_models.create_1d_conv_core_model(input_shape)
                # core_model = mixer.create_mixer_core_model(
                #     input_shape=(300, 18),  # (T, C)
                #     patch_size=(9, 300),  # divides 18 and 300
                #     embed_dim=256,
                #     token_dim=128,
                #     channel_dim=512,
                #     num_blocks=6,
                #     dropout=0.1,
                #     use_rgb_embedding=True,  # keep True unless you want a pure 1-ch embed
                #     rgb_kernel_t=15,
                    # patch_size=(1, 50),  # divides 18 and 300
                    # embed_dim=320,
                    # token_dim=256,
                    # channel_dim=768,
                    # num_blocks=12,
                    # dropout=0.002,
                    # use_rgb_embedding=True,  # keep True unless you want a pure 1-ch embed
                    # rgb_kernel_t=15,
                # )

            else:  # Load the previous model and extract the core model if it does exist
                if verbose > 0:
                    print(f"Loading previous model {previous_config['trained_model_path']}")
                # previous_model = torch.load(previous_config['trained_model_path'])
                previous_model = self_har_utilities.initialize_and_load_model(previous_config['trained_model_path'],
                                                                              previous_config['type'],
                                                                            output_shape, input_shape, optimizer_type,
                                                                            transform_funcs_names,
                                                                            use_stacked_transform_heads)

                core_model = self_har_models.extract_core_model(previous_model)
            # Attach multitask head to the core model without the har head
            transform_model = self_har_models.attach_multitask_transform_head(core_model,
                                                                              input_shape=input_shape,
                                                                              output_tasks=transform_funcs_names,
                                                                              optimizer=optimizer,
                                                                              use_stacked_transform_heads=use_stacked_transform_heads
                                                                              )
            if verbose > 0:
                # Print model summary
                print("Model Summary:")
                summary(transform_model['model'], input_shape)

                # Prepare dataset for transformation discrimination
                print(
                    f"Dataset for transformation discrimination shape: {prepared_datasets['unlabelled_combined'].shape}")
            # Create the augmented dataset and labels
            if 'target' in experiment_config['data_type'] and 'source' in experiment_config['data_type']:
                multitask_transform_dataset = self_har_utilities.create_individual_transform_dataset(
                    prepared_datasets['unlabelled_combined'], transform_funcs_vectorized,
                    datasets_flag=experiment_config['data_type'], profiler_context=diagnostics_context)
            elif 'target' in experiment_config['data_type']:
                multitask_transform_dataset = self_har_utilities.create_individual_transform_dataset(
                    prepared_datasets['unlabelled']['train'][0], transform_funcs_vectorized,
                    datasets_flag=experiment_config['data_type'], profiler_context=diagnostics_context)
            elif 'source' in experiment_config['data_type']:
                multitask_transform_dataset = self_har_utilities.create_individual_transform_dataset(
                    prepared_datasets['labelled']['train'][0], transform_funcs_vectorized,
                    datasets_flag=experiment_config['data_type'], profiler_context=diagnostics_context)

            # Create the training, validation set
            multitask_transform_train = (multitask_transform_dataset[0],
                                         self_har_utilities.map_multitask_y(multitask_transform_dataset[1],
                                                                            transform_funcs_names),
                                         np.ones((multitask_transform_dataset[0].shape[0],), dtype=np.float32)
                                         )
            if profiler is not None:
                _profile_start = time.perf_counter()
            multitask_split = self_har_utilities.multitask_train_test_split(multitask_transform_train,
                                                                            test_size=0.10,
                                                                            random_seed=seed
                                                                            )
            if profiler is not None:
                profiler.add_event("train_validation_split", time.perf_counter() - _profile_start, round_index=i)
            multitask_train = (multitask_split[0], multitask_split[1], multitask_split[2])
            multitask_val = (multitask_split[3], multitask_split[4], multitask_split[5])

            # Training rate schedule
            def training_rate_schedule(epoch):
                rate = (0.5 ** (epoch // 15))
                if verbose > 0:
                    print(f"RATE: {rate}")  # Optionally print the rate
                    print(f"LR: {initial_learning_rate * rate}")  # Optionally print the current learning rate
                return rate

            optimizer = self_har_utilities.optimizer_selection(optimizer_type,
                                                               model=core_model,
                                                               initial_learning_rate=initial_learning_rate)

            training_schedule_callback = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=training_rate_schedule)
            # Model training and get the best and last model
            best_transform_model_file_name, last_transform_pre_train_model_file_name = (
                self_har_trainers.composite_train_model(full_model=transform_model,
                                                        training_set=multitask_train,
                                                        validation_set=multitask_val,
                                                        test_set=prepared_datasets['labelled']['test'],
                                                        unlabelled_set=prepared_datasets['unlabelled'],
                                                        working_directory=working_directory,
                                                        callbacks=[training_schedule_callback],
                                                        epochs=epochs,
                                                        batch_size=batch_size,
                                                        tag=tag,
                                                        use_tensor_board_logging=use_tensor_board_logging,
                                                        verbose=verbose,
                                                        labelled_dataset=labelled_dataset_path,
                                                        unlabelled_dataset=unlabelled_dataset_path,
                                                        experiment_type=experiment_type,
                                                        consistency_evaluation=consistency_evaluation,
                                                        initial_learning_rate=initial_learning_rate,
                                                        coefficient_for_augmentation_loss=coefficient_for_augmentation_loss,
                                                        weight_decay=weight_decay,
                                                        diagnostics_context=diagnostics_context
                                                        ))

            experiment_config['trained_model_path'] = best_transform_model_file_name
            experiment_config['trained_model_type'] = 'transform_model'

        # For the har_full_train or har_full_fine_tune or har_linear_train experiment
        if (experiment_type == 'har_full_train' or experiment_type == 'har_full_fine_tune'
                or experiment_type == 'har_linear_train'):

            # Create a new mode if there is no previously trained model otherwise load the previous model
            is_core_model = False
            if (previous_config is None
                    or get_config_default_value_if_none(previous_config, 'trained_model_path', set_value=False) == ''):
                if verbose > 0:
                    print("Creating new model...")
                # Create 1d conv core model
                # core_model = MlpMixer.create_MLPMixer_core_model(image_size=28, patch_size=128, num_classes=10, channel_dim=128, depth=4, token_dim=64)
                """
                core_model = MlpMixer.create_mlp_mixer_core_model(input_shape=input_shape, num_classes=output_shape,
                                                                  patch_size=input_shape[1], num_tokens=input_shape[0],
                                                                  embedding_dim=input_shape[0], depth=5, dropout=0.1,
                                                                  token_dim=input_shape[0], channel_dim=input_shape[0])
                """
                core_model = self_har_models.create_1d_conv_core_model(input_shape)
                # core_model = mixer.create_mixer_core_model(
                #     input_shape=(300, 18),  # (T, C)
                #     patch_size=(9, 300),  # divides 18 and 300
                #     embed_dim=256,
                #     token_dim=128,
                #     channel_dim=512,
                #     num_blocks=6,
                #     dropout=0.1,
                #     use_rgb_embedding=True,  # keep True unless you want a pure 1-ch embed
                #     rgb_kernel_t=15,
                # )

                is_core_model = True
            else:
                if verbose > 0:
                    print(f"Loading previous model {previous_config['trained_model_path']}")
                # previous_model = torch.load(previous_config['trained_model_path'])  # Load the previous model
                if profiler is not None:
                    profiler.sync_cuda()
                    _profile_start = time.perf_counter()
                previous_model = self_har_utilities.initialize_and_load_model(previous_config['trained_model_path'],
                                                                              previous_config['type'],
                                                                              output_shape, input_shape, optimizer_type,
                                                                              transform_funcs_names,
                                                                              use_stacked_transform_heads)
                if profiler is not None:
                    profiler.sync_cuda()
                    profiler.add_event("model_load", time.perf_counter() - _profile_start, round_index=i)

                # Extract the suitable model from the previous model
                if experiment_type == 'har_linear_train':
                    core_model = self_har_models.extract_core_model(
                        previous_model)  # For the har linear training extract the core model
                    is_core_model = True
                elif get_config_default_value_if_none(previous_config, 'trained_model_type') == 'har_model':
                    har_model = previous_model  # Copy the model if it was the har model (Teacher model)
                    is_core_model = False
                elif previous_config['trained_model_type'] == 'transform_with_har_model':
                    har_model = self_har_models.extract_har_model(previous_model, optimizer=optimizer,
                                                                  model_name=tag)  # Extract the classification student model from the multitask student model (Remove all binary classification)
                    is_core_model = False
                else:
                    core_model = self_har_models.extract_core_model(
                        previous_model)  # Extract the core model if none of the above
                    is_core_model = True

            # Check if core model is true
            if is_core_model:

                # Experiment_type of har_linear_train
                if experiment_type == 'har_linear_train':
                    self_har_models.set_freeze_layers(core_model,
                                                      num_freeze_layer_index=None)  # Freeze all layers in the core model
                    har_model = self_har_models.attach_linear_classification_head(core_model,
                                                                                  output_shape,
                                                                                  input_shape,
                                                                                  optimizer=optimizer,
                                                                                  model_name="Linear"
                                                                                  )  # Add trainable linear layer to the core model

                # Experiment_type of har_full_train
                elif experiment_type == 'har_full_train':
                    # Set the Self_har_model
                    self_har_models.set_freeze_layers(core_model, num_freeze_layer_index=0)  # Don't freeze any layer

                    # Example: T=300, C=9, patch=(3,25) → S = (9/3)*(300/25)=3*12=36 tokens
                    # core_model = mixer.create_mixer_core_model(
                    #     input_shape=(300, 18),  # (T, C)
                    #     patch_size=(9, 300),  # divides 18 and 300
                    #     embed_dim=256,
                    #     token_dim=128,
                    #     channel_dim=512,
                    #     num_blocks=6,
                    #     dropout=0.1,
                    #     use_rgb_embedding=True,  # keep True unless you want a pure 1-ch embed
                    #     rgb_kernel_t=15,
                    # )

                    har_model = self_har_models.attach_full_har_classification_head(core_model,
                                                                                    output_shape,
                                                                                    input_shape,
                                                                                    optimizer=optimizer,
                                                                                    num_units=1024,
                                                                                    model_name="HAR"
                                                                                    )


                elif experiment_type == 'har_full_fine_tune':
                    self_har_models.set_freeze_layers(core_model,
                                                      num_freeze_layer_index=2)  # Freeze 5 layers in the core model
                    har_model = self_har_models.attach_full_har_classification_head(core_model,
                                                                                    output_shape,
                                                                                    input_shape,
                                                                                    optimizer=optimizer,
                                                                                    num_units=1024,
                                                                                    model_name="HAR"
                                                                                    )  # Add trainable classification linear layer to the core model
            else:
                # Don't freeze any layer for the har full training
                if experiment_type == 'har_full_train':
                    self_har_models.set_freeze_layers(self_har_models.extract_core_model(har_model),
                                                      num_freeze_layer_index=0
                                                      )

                # Freeze the first 5 layer for the har full fine-tuning
                elif experiment_type == 'har_full_fine_tune':
                    if isinstance(har_model, dict):
                        self_har_models.set_freeze_layers(self_har_models.extract_core_model(har_model['model']),
                                                          num_freeze_layer_index=2
                                                          )
                    else:
                        self_har_models.set_freeze_layers(self_har_models.extract_core_model(har_model),
                                                          num_freeze_layer_index=2
                                                          )

            def training_rate_schedule(epoch):
                """
                Learning rate schedule function for training a neural network over multiple epochs.

                Parameters:
                - epoch: The current epoch during training.

                Returns:
                - rate: The learning rate to be used for the current epoch.

                This function is typically used as part of a callback for a neural network training process.
                It adjusts the learning rate based on the current epoch, allowing for dynamic learning rate changes.

                Usage:
                - To use this learning rate schedule in your training process, pass it as a callback when fitting a model.
                - Example: `training_schedule_callback = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=training_rate_schedule)

                Note:
                - You may need to set the `initial_learning_rate` and `verbose` values outside of this function
                  before using it in the learning rate scheduler callback.
                """
                rate = 1.0  # Set the initial learning rate
                if verbose > 0:
                    print(f"RATE: {rate}")  # Optionally print the rate
                    print(f"LR: {initial_learning_rate * rate}")  # Optionally print the current learning rate
                return rate

            optimizer = self_har_utilities.optimizer_selection(optimizer_type,
                                                               model=core_model,
                                                               initial_learning_rate=initial_learning_rate)

            training_schedule_callback = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=training_rate_schedule)

            if generate_pseudo_labels:
                if diagnostics_context is not None:
                    sync_cuda()
                    mc_scoring_start = time.perf_counter()
                np_self_labelled = samples_selection.selection_methods(selection_method, prepared_datasets,
                                                                       teacher_model, working_directory,
                                                                       previous_config, experiment_config,
                                                                       batch_size, output_shape,
                                                                       consistency_filter_steps, labelled_repeat,
                                                                       experiment_configs, input_shape, optimizer_type,
                                                                       transform_funcs_names,
                                                                       testing_consistency_evaluation,
                                                                       diagnostics_context=diagnostics_context)
                if diagnostics_context is not None:
                    sync_cuda()
                    diagnostics_context["totals"]["mc_scoring"] += time.perf_counter() - mc_scoring_start
                # Convert the Prob. to one hot value
                # np_self_labelled = (np_self_labelled[0], self_har_utilities.to_one_hot(np_self_labelled[1]),
                #                     np_self_labelled[2], np_self_labelled[3])

            # Create a LearningRateScheduler callback using the training_rate_schedule function
            # training_schedule_callback = tf.keras.callbacks.LearningRateScheduler(training_rate_schedule)

            def reshape_to_4d(data_tuple):
                """
                Reshapes the first element of a tuple (which is a 3D array) into a 4D array by adding an extra dimension at the end.
                The second element of the tuple remains unchanged.

                Parameters:
                - data_tuple (tuple): A tuple where the first element is a 3D NumPy array to be reshaped,
                                       and the second element is unchanged.

                Returns:
                - tuple: A tuple with the reshaped 4D array as the first element and the second element unchanged.
                """
                # Ensure the first element is a 3D array
                if len(data_tuple[0].shape) != 3:
                    raise ValueError("The first element of the tuple must be a 3D array")

                # Reshape the first element (3D to 4D)
                reshaped_data = np.reshape(data_tuple[0], (
                    data_tuple[0].shape[0], data_tuple[0].shape[1], data_tuple[0].shape[2], 1))

                # Return the tuple with the reshaped first element and the unchanged second element
                return (reshaped_data, data_tuple[1])

            # train the model and save the best and the last model
            if selection_method == "none":
                best_har_model_file_name, last_har_model_file_name = self_har_trainers.composite_train_model(
                    full_model=har_model,
                    # training_set=reshape_to_4d(prepared_datasets['labelled']['train']),
                    # validation_set=reshape_to_4d(prepared_datasets['labelled']['val']),
                    # test_set=reshape_to_4d(prepared_datasets['labelled']['test']),
                    training_set=prepared_datasets['labelled']['train'],
                    validation_set=prepared_datasets['labelled']['val'],
                    test_set=prepared_datasets['labelled']['test'],
                    unlabelled_set=prepared_datasets['unlabelled'],
                    working_directory=working_directory,
                    callbacks=[training_schedule_callback],
                    epochs=epochs,
                    batch_size=batch_size,
                    tag=tag,
                    use_tensor_board_logging=use_tensor_board_logging,
                    verbose=verbose,
                    labelled_dataset=labelled_dataset_path,
                    unlabelled_dataset=unlabelled_dataset_path,
                    experiment_type=experiment_type,
                    consistency_evaluation=consistency_evaluation,
                    initial_learning_rate=initial_learning_rate,
                    coefficient_for_augmentation_loss=coefficient_for_augmentation_loss,
                    weight_decay=weight_decay,
                    diagnostics_context=diagnostics_context
                )
            else:

                if profiler is not None:
                    _profile_start = time.perf_counter()
                pre_train_split = sklearn.model_selection.train_test_split(np_self_labelled[0],
                                                                           np_self_labelled[1],
                                                                           test_size=0.10,
                                                                           random_state=42
                                                                           )
                if profiler is not None:
                    profiler.add_event("train_validation_split", time.perf_counter() - _profile_start, round_index=i)
                best_har_model_file_name, last_har_model_file_name = self_har_trainers.composite_train_model(
                    full_model=har_model,
                    training_set=(pre_train_split[0], pre_train_split[2]),
                    validation_set=(pre_train_split[1], pre_train_split[3]),
                    test_set=prepared_datasets['labelled']['test'],
                    unlabelled_set=prepared_datasets['unlabelled'],
                    working_directory=working_directory,
                    callbacks=[training_schedule_callback],
                    epochs=epochs,
                    batch_size=batch_size,
                    tag=tag,
                    use_tensor_board_logging=use_tensor_board_logging,
                    verbose=verbose,
                    labelled_dataset=labelled_dataset_path,
                    unlabelled_dataset=unlabelled_dataset_path,
                    experiment_type=experiment_type,
                    consistency_evaluation=consistency_evaluation,
                    initial_learning_rate=initial_learning_rate,
                    coefficient_for_augmentation_loss=coefficient_for_augmentation_loss,
                    weight_decay=weight_decay,
                    diagnostics_context=diagnostics_context
                )

            # Save the trained model path and type
            experiment_config['trained_model_path'] = best_har_model_file_name
            experiment_config['trained_model_type'] = 'har_model'

        # For the self_training or self_har experiments
        if experiment_type == 'self_training' or experiment_type == 'self_har':
            # Load the unlabelled dataset into prepared datasets
            if 'unlabelled' not in prepared_datasets:
                prepared_datasets = load_unlabelled_dataset(prepared_datasets,
                                                            args.unlabelled_dataset_path,
                                                            window_size,
                                                            labelled_repeat,
                                                            max_unlabelled_windows=args.max_unlabelled_windows,
                                                            verbose=verbose,
                                                            activity_mapping=activity_mapping
                                                            )

            # Load the previous model, which is the teacher model, if it does not exist break
            if previous_config is None or get_config_default_value_if_none(previous_config, 'trained_model_path',
                                                                           set_value=False) == '':
                print("ERROR No previous model for self-training")
                break
            else:
                if verbose > 0:
                    print(f"Loading previous model {previous_config['trained_model_path']}")
                # teacher_model = torch.load(previous_config['trained_model_path'])
                if profiler is not None:
                    profiler.sync_cuda()
                    _profile_start = time.perf_counter()
                teacher_model = self_har_utilities.initialize_and_load_model(previous_config['trained_model_path'],
                                                                             previous_config['type'],
                                                                              output_shape, input_shape, optimizer_type,
                                                                              transform_funcs_names,
                                                                              use_stacked_transform_heads)
                if profiler is not None:
                    profiler.sync_cuda()
                    profiler.add_event("model_load", time.perf_counter() - _profile_start, round_index=i)

            if verbose > 0:
                print("Unlabelled Dataset Shape", prepared_datasets['unlabelled_combined'].shape)

            # teacher_model.predict(prepared_datasets['unlabelled']['train'][0], batch_size=batch_size)
            # Create pseudo label for the unlabelled data using the teacher model and select based on selection method
            if generate_pseudo_labels:
                if diagnostics_context is not None:
                    sync_cuda()
                    mc_scoring_start = time.perf_counter()
                np_self_labelled = samples_selection.selection_methods(selection_method, prepared_datasets,
                                                                       teacher_model, working_directory,
                                                                       previous_config, experiment_config,
                                                                       batch_size, output_shape,
                                                                       consistency_filter_steps, labelled_repeat,
                                                                       experiment_configs, input_shape, optimizer_type,
                                                                       transform_funcs_names,
                                                                       testing_consistency_evaluation,
                                                                       diagnostics_context=diagnostics_context)
                if diagnostics_context is not None:
                    sync_cuda()
                    diagnostics_context["totals"]["mc_scoring"] += time.perf_counter() - mc_scoring_start
                # Convert the Prob. to one hot value
                # np_self_labelled = (np_self_labelled[0], self_har_utilities.to_one_hot(np_self_labelled[1]),
                #                     np_self_labelled[2], np_self_labelled[3])

            # Create augmented dataset for the pseudo labelled dataset (np_self_labelled), where the multitask_x is the
            # non-augmented dataset and the 8 augmented one. Multitask_transform_y is the augmentation labels.
            # Multitask_har_y is the pseudo labels created by the teacher model
            multitask_X, multitask_transform_y, multitask_har_y, multitask_dataset_flag = self_har_utilities.create_individual_transform_dataset(
                np_self_labelled[0],
                transform_funcs_vectorized,
                other_labels=np_self_labelled[1],
                datasets_flag=np_self_labelled[2],
                profiler_context=diagnostics_context
            )

            # Create the core model for the multi_task student model
            core_model = self_har_models.create_1d_conv_core_model(input_shape)
            # core_model = mixer.create_mixer_core_model(
            #     input_shape=(300, 18),  # (T, C)
            #     patch_size=(9, 300),  # divides 18 and 300
            #     embed_dim=256,
            #     token_dim=128,
            #     channel_dim=512,
            #     num_blocks=6,
            #     dropout=0.1,
            #     use_rgb_embedding=True,  # keep True unless you want a pure 1-ch embed
            #     rgb_kernel_t=15,
            # )

            def training_rate_schedule(epoch):
                """
                Learning rate schedule function for training a neural network over multiple epochs.

                Parameters:
                - epoch: The current epoch during training.

                Returns:
                - rate: The learning rate to be used for the current epoch.

                This function is typically used as part of a callback for a neural network training process.
                It adjusts the learning rate based on the current epoch, allowing for dynamic learning rate changes.

                Usage:
                - To use this learning rate schedule in your training process, pass it as a callback when fitting a model.
                - Example: `training_schedule_callback = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=training_rate_schedule)`

                Note:
                - You may need to set the `initial_learning_rate` and `verbose` values outside of this function
                  before using it in the learning rate scheduler callback.
                """
                rate = (0.5 ** (epoch // 15))
                if verbose > 0:
                    print(f"RATE: {rate}")  # Optionally print the rate
                    print(f"LR: {initial_learning_rate * rate}")  # Optionally print the current learning rate
                return rate

            #
            # optimizer = self_har_utilities.optimizer_selection(optimizer_type,
            #                                                    core_model=core_model,
            #                                                    initial_learning_rate=initial_learning_rate)

            optimizer = self_har_utilities.optimizer_selection(optimizer_type,
                                                               model=core_model,
                                                               initial_learning_rate=initial_learning_rate)
            # Create a LearningRateScheduler callback using the training_rate_schedule function
            training_schedule_callback = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=training_rate_schedule)

            # Check the experiment type
            if experiment_type == 'self_training':
                student_pre_train_dataset = np_self_labelled

                student_model = self_har_models.attach_full_har_classification_head(core_model,
                                                                                    output_shape,
                                                                                    input_shape,
                                                                                    optimizer=optimizer,
                                                                                    model_name="StudentPreTrain"
                                                                                    )
                summary(student_model["model"], input_shape)

                if profiler is not None:
                    _profile_start = time.perf_counter()
                pre_train_split = sklearn.model_selection.train_test_split(student_pre_train_dataset[0],
                                                                           student_pre_train_dataset[1],
                                                                           test_size=0.10,
                                                                           random_state=42
                                                                           )
                if profiler is not None:
                    profiler.add_event("train_validation_split", time.perf_counter() - _profile_start, round_index=i)

                student_pre_train_split_train = (pre_train_split[0], pre_train_split[2])
                student_pre_train_split_val = (pre_train_split[1], pre_train_split[3])

            else:
                # Map the individual task_transform_y to their transform_funcs_names and har(the non-augmented dataset)
                multitask_transform_y_mapped = self_har_utilities.map_multitask_y(multitask_transform_y,
                                                                                  transform_funcs_names)
                multitask_transform_y_mapped['har'] = multitask_har_y

                # Labels and data dictionary
                self_har_train = (multitask_X, multitask_transform_y_mapped, multitask_dataset_flag)
                student_pre_train_dataset = self_har_train \
 \
                    # Create the multitask student model
                student_model = self_har_models.attach_multitask_transform_head(core_model,
                                                                                output_tasks=transform_funcs_names,
                                                                                input_shape=input_shape,
                                                                                optimizer=optimizer,
                                                                                with_har_head=True,
                                                                                har_output_shape=output_shape,
                                                                                num_units_har=1024,
                                                                                model_name="StudentPreTrain",
                                                                                use_stacked_transform_heads=use_stacked_transform_heads
                                                                                )

                summary(student_model["model"], input_shape)

                # Split the student_pre_train_dataset into training and validation set
                if profiler is not None:
                    _profile_start = time.perf_counter()
                pre_train_split = self_har_utilities.multitask_train_test_split(student_pre_train_dataset,
                                                                                test_size=0.10,
                                                                                random_seed=seed
                                                                                )
                if profiler is not None:
                    profiler.add_event("train_validation_split", time.perf_counter() - _profile_start, round_index=i)

                student_pre_train_split_train = (pre_train_split[0], pre_train_split[1], pre_train_split[2])
                student_pre_train_split_val = (pre_train_split[3], pre_train_split[4], pre_train_split[5])

            # Train the multitask student model and save the best and last student model
            best_student_pre_train_file_name, last_student_pre_train_file_name = (
                self_har_trainers.composite_train_model(full_model=student_model,
                                                        training_set=student_pre_train_split_train,
                                                        validation_set=student_pre_train_split_val,
                                                        test_set=prepared_datasets['labelled']['test'],
                                                        unlabelled_set=prepared_datasets['unlabelled'],
                                                        working_directory=working_directory,
                                                        callbacks=[training_schedule_callback],
                                                        epochs=epochs,
                                                        batch_size=batch_size,
                                                        tag=tag,
                                                        use_tensor_board_logging=use_tensor_board_logging,
                                                        verbose=verbose,
                                                        labelled_dataset=labelled_dataset_path,
                                                        unlabelled_dataset=unlabelled_dataset_path,
                                                        experiment_type=experiment_type,
                                                        consistency_evaluation=consistency_evaluation,
                                                        initial_learning_rate=initial_learning_rate,
                                                        coefficient_for_augmentation_loss=coefficient_for_augmentation_loss,
                                                        weight_decay=weight_decay,
                                                        diagnostics_context=diagnostics_context
                                                        )
            )

            # Add the model path and type to the experiment configuration
            experiment_config['trained_model_path'] = best_student_pre_train_file_name
            if experiment_type == 'self_training':
                experiment_config['trained_model_type'] = 'har_model'
            else:
                experiment_config['trained_model_type'] = 'transform_with_har_model'

        # For the eval_har
        if get_config_default_value_if_none(experiment_config, 'eval_har', set_value=False):
            if diagnostics_context is not None:
                sync_cuda()
                evaluation_start = time.perf_counter()
            # Load the model for evaluation, Check which one is it the best model or the last model
            if get_config_default_value_if_none(experiment_config, 'trained_model_type') == 'har_model':
                # best_har_model = torch.load(experiment_config['trained_model_path'])
                if profiler is not None:
                    profiler.sync_cuda()
                    _profile_start = time.perf_counter()
                best_har_model = self_har_utilities.initialize_and_load_model(experiment_config['trained_model_path'],
                                                                              experiment_config['type'],
                                                                              output_shape, input_shape, optimizer_type,
                                                                              transform_funcs_names,
                                                                              use_stacked_transform_heads)
                if profiler is not None:
                    profiler.sync_cuda()
                    profiler.add_event("model_load", time.perf_counter() - _profile_start, round_index=i)

            elif get_config_default_value_if_none(experiment_config,
                                                  'trained_model_type') == 'transform_with_har_model':
                # previous_model = torch.load(experiment_config['trained_model_path'])
                if profiler is not None:
                    profiler.sync_cuda()
                    _profile_start = time.perf_counter()
                previous_model = self_har_utilities.initialize_and_load_model(experiment_config['trained_model_path'],
                                                                              experiment_config['type'],
                                                                              output_shape, input_shape, optimizer_type,
                                                                              transform_funcs_names,
                                                                              use_stacked_transform_heads)
                if profiler is not None:
                    profiler.sync_cuda()
                    profiler.add_event("model_load", time.perf_counter() - _profile_start, round_index=i)

                best_har_model = self_har_models.extract_har_model(previous_model, optimizer=optimizer,
                                                                   model_name=tag)  # Extract the har model if the model has multitask head
            else:
                continue

            # Make a prediction for the testing dataset
            pred = self_har_trainers.torch_model_predict(best_har_model, prepared_datasets['labelled']['test'],
                                                         batch_size, shuffle=False)

            # pred = self_har_trainers.torch_model_predict(best_har_model, prepared_datasets['labelled']['test'][0], batch_size)
            # Evaluation based on the ground truth label
            eval_results = self_har_utilities.evaluate_model_simple(pred, prepared_datasets['labelled']['test'][1])

            pred_val = self_har_trainers.torch_model_predict(best_har_model, prepared_datasets['labelled']['val'],
                                                             batch_size, shuffle=False)

            # Evaluation based on the ground truth label
            eval_results_val = self_har_utilities.evaluate_model_simple(pred_val,
                                                                        prepared_datasets['labelled']['val'][1])

            # Plot performance vs. number of filtered sample for labelled dataset.
            if visualization:
                if probability_evaluation:
                    plot_performance_vs_top_k_selected_per_class(y_pred=pred,
                                                                 y_true=prepared_datasets['labelled']['test'][1],
                                                                 data=prepared_datasets['labelled']['test'][0],
                                                                 eval_type='F1 Weighted',
                                                                 dataset_name=labelled_dataset_path,
                                                                 dataset_type="Source",
                                                                 working_directory=working_directory,
                                                                 model=experiment_config["tag"],
                                                                 selection_type="Probability",
                                                                 tag=tag,
                                                                 experiment_type=experiment_type,
                                                                 step=step,
                                                                 percentage=experiment_config['percentage']
                                                                 )

                    plot_performance_vs_selection(y_pred=pred,
                                                  y_true=prepared_datasets['labelled']['test'][1],
                                                  eval_type='F1 Weighted',
                                                  dataset_name=labelled_dataset_path,
                                                  dataset_type="Source",
                                                  working_directory=working_directory,
                                                  model=experiment_config["tag"],
                                                  selection_type="Probability",
                                                  tag=tag,
                                                  experiment_type=experiment_type
                                                  )

                if consistency_evaluation:
                    plot_performance_vs_top_k_selected_per_class(y_pred=pred,
                                                                 y_true=prepared_datasets['labelled']['test'][1],
                                                                 data=prepared_datasets['labelled']['test'][0],
                                                                 eval_type='F1 Weighted',
                                                                 dataset_name=labelled_dataset_path,
                                                                 dataset_type="Source",
                                                                 working_directory=working_directory,
                                                                 model=experiment_config["tag"],
                                                                 selection_type="Consistency",
                                                                 tag=tag,
                                                                 experiment_type=experiment_type,
                                                                 step=step,
                                                                 percentage=experiment_config['percentage']
                                                                 )

                    plot_performance_vs_selection(y_pred=pred,
                                                  y_true=prepared_datasets['labelled']['test'][1],
                                                  eval_type='F1 Weighted',
                                                  dataset_name=labelled_dataset_path,
                                                  dataset_type="Source",
                                                  working_directory=working_directory,
                                                  model=experiment_config["tag"],
                                                  selection_type="Consistency",
                                                  tag=tag,
                                                  experiment_type=experiment_type
                                                  )

                if consistency_over_time_evaluation:
                    plot_performance_vs_samples_of_consistency_over_time(y_pred=pred,
                                                                         y_true=prepared_datasets['labelled']['test'][
                                                                             1],
                                                                         dataset=prepared_datasets['labelled']['test'][
                                                                             0],
                                                                         steps=consistency_filter_steps,
                                                                         num_activity=len(prepared_datasets['labelled']
                                                                                          ['label_map']),
                                                                         eval_type='F1 Weighted',
                                                                         dataset_name=labelled_dataset_path,
                                                                         dataset_type="Source",
                                                                         working_directory=working_directory,
                                                                         model=experiment_config["tag"],
                                                                         plot_bad_samples=False,
                                                                         step=step
                                                                         )

            if eval_on_unlabeled_dataset:
                # Make a prediction for the unlabelled dataset
                unlabelled_pred = self_har_trainers.torch_model_predict(best_har_model,
                                                                        prepared_datasets['unlabelled']['train'],
                                                                        batch_size, shuffle=False)
                # unlabelled_pred = self_har_trainers.torch_model_predict(best_har_model, prepared_datasets['unlabelled']['train'][0], batch_size)
                """
                # Filter predictions using consistency over time and plot performance vs. filter.
                filtered_pred, filtered_true, _, _ = samples_selection.samples_selection_using_consistency_over_time(
                    unlabelled_pred, prepared_datasets['unlabelled']['train'][1], window_size=2)

                if consistency_over_time_evaluation:
                    filtered_dataset, selected_good_samples_per_class, selected_bad_samples_per_class = (
                        samples_selection.select_samples(y_pred=unlabelled_pred,
                                                          y_true=prepared_datasets['unlabelled']['train'][1],
                                                          dataset=prepared_datasets['unlabelled']['train'][0],
                                                          steps=consistency_filter_steps,
                                                          num_activity=len(prepared_datasets['labelled']['label_map']),
                                                          num_samples_per_class=get_config_default_value_if_none(
                                                              experiment_config, 'self_training_samples_per_class')
                                                          ))

                """
                # Plot performance vs. number of filtered sample for unlabelled dataset.
                if visualization:
                    if probability_evaluation:
                        plot_performance_vs_top_k_selected_per_class(y_pred=unlabelled_pred,
                                                                     y_true=prepared_datasets['unlabelled']['train'][1],
                                                                     data=prepared_datasets['unlabelled']['train'][0],
                                                                     eval_type='F1 Weighted',
                                                                     dataset_name=unlabelled_dataset_path,
                                                                     dataset_type="Target",
                                                                     working_directory=working_directory,
                                                                     model=experiment_config["tag"],
                                                                     selection_type="Probability",
                                                                     tag=tag,
                                                                     experiment_type=experiment_type,
                                                                     step=step,
                                                                     percentage=experiment_config['percentage']
                                                                     )

                        plot_performance_vs_selection(y_pred=unlabelled_pred,
                                                      y_true=prepared_datasets['unlabelled']['train'][1],
                                                      eval_type='F1 Weighted',
                                                      dataset_name=unlabelled_dataset_path,
                                                      dataset_type="Target",
                                                      working_directory=working_directory,
                                                      model=experiment_config["tag"],
                                                      selection_type="Probability",
                                                      tag=tag,
                                                      experiment_type=experiment_type
                                                      )

                    if consistency_evaluation:
                        plot_performance_vs_top_k_selected_per_class(y_pred=unlabelled_pred,
                                                                     y_true=prepared_datasets['unlabelled']['train'][1],
                                                                     data=prepared_datasets['unlabelled']['train'][0],
                                                                     eval_type='F1 Weighted',
                                                                     dataset_name=unlabelled_dataset_path,
                                                                     dataset_type="Target",
                                                                     working_directory=working_directory,
                                                                     model=experiment_config["tag"],
                                                                     selection_type="Consistency",
                                                                     tag=tag,
                                                                     experiment_type=experiment_type,
                                                                     step=step,
                                                                     percentage=experiment_config['percentage']
                                                                     )

                        plot_performance_vs_selection(y_pred=unlabelled_pred,
                                                      y_true=prepared_datasets['unlabelled']['train'][1],
                                                      eval_type='F1 Weighted',
                                                      dataset_name=unlabelled_dataset_path,
                                                      dataset_type="Target",
                                                      working_directory=working_directory,
                                                      model=experiment_config["tag"],
                                                      selection_type="Consistency",
                                                      tag=tag,
                                                      experiment_type=experiment_type
                                                      )

                    if testing_consistency_evaluation:
                        teacher_model = best_har_model
                        vars = (
                            'testing consistency' , prepared_datasets,
                            teacher_model, working_directory,
                            experiment_config, experiment_config,
                            batch_size, output_shape,
                            consistency_filter_steps, labelled_repeat,
                            experiment_configs, input_shape, optimizer_type,
                            transform_funcs_names, testing_consistency_evaluation
                        )
                        plot_performance_vs_top_k_selected_per_class(y_pred=unlabelled_pred,
                                                                     y_true=prepared_datasets['unlabelled']['train'][1],
                                                                     data=prepared_datasets['unlabelled']['train'][0],
                                                                     eval_type='F1 Weighted',
                                                                     dataset_name=unlabelled_dataset_path,
                                                                     dataset_type="Target",
                                                                     working_directory=working_directory,
                                                                     model=experiment_config["tag"],
                                                                     selection_type="Testing Consistency",
                                                                     tag=tag,
                                                                     experiment_type=experiment_type,
                                                                     step=step,
                                                                     percentage=experiment_config['percentage'],
                                                                     vars=vars
                                                                     )


                    if consistency_over_time_evaluation:
                        plot_performance_vs_samples_of_consistency_over_time(y_pred=unlabelled_pred,
                                                                             y_true=prepared_datasets['unlabelled']
                                                                             ['train'][1],
                                                                             dataset=prepared_datasets['unlabelled']
                                                                             ['train'][0],
                                                                             steps=consistency_filter_steps,
                                                                             num_activity=len(prepared_datasets
                                                                                              ['labelled'][
                                                                                                  'label_map']),
                                                                             eval_type='F1 Weighted',
                                                                             dataset_name=unlabelled_dataset_path,
                                                                             dataset_type="Target",
                                                                             working_directory=working_directory,
                                                                             model=experiment_config["tag"],
                                                                             plot_bad_samples=False,
                                                                             step=step
                                                                             )

                # Evaluation based on the ground truth label for unlabeled dataset
                eval_results_unlabelled = self_har_utilities.evaluate_model_simple(unlabelled_pred,
                                                                                   prepared_datasets['unlabelled']
                                                                                   ['train'][1]
                                                                                   )

            if verbose > 0:
                print("Testing:", eval_results)  # Print the evaluation result
                print("Validation:", eval_results_val)  # Print the evaluation result

                if eval_on_unlabeled_dataset:
                    print("Unlabelled:", eval_results_unlabelled)  # Print the evaluation result for unlabelled dataset

            # Perform evaluation using consistency-based criteria
            if consistency_evaluation and False:
                samples_selection.evaluation_using_consistency(working_directory,
                                                               tag,
                                                               experiment_type,
                                                               best_har_model,
                                                               prepared_datasets,
                                                               pred_th=0.9,
                                                               cons_th=1
                                                               )

            # Save the evaluation results into the experiment configuration
            experiment_config['eval_results'] = eval_results
            experiment_config_val['eval_results'] = eval_results_val
            experiment_config_val['eval_results'] = eval_results_val
            experiment_configs_val[i]['eval_results'] = eval_results_val

            if eval_on_unlabeled_dataset:
                experiment_config_unlabelled['eval_results'] = eval_results_unlabelled
                experiment_configs_unlabelled[i]['eval_results'] = eval_results_unlabelled

            if diagnostics_context is not None:
                from mc_sensitivity_test import sensitivity_io
                sync_cuda()
                evaluation_time_seconds = time.perf_counter() - evaluation_start
                diagnostics_context["totals"]["evaluation"] += evaluation_time_seconds
                metrics_for_sensitivity = eval_results_unlabelled if eval_on_unlabeled_dataset else eval_results
                sensitivity_io.save_round_metrics(diagnostics_context, metrics_for_sensitivity)
                sensitivity_io.save_round_timing(diagnostics_context, {
                    "training_time_seconds": diagnostics_context["totals"].get("training", 0.0) - round_training_start_total,
                    "validation_time_seconds": diagnostics_context["totals"].get("validation", 0.0) - round_validation_start_total,
                    "mc_scoring_time_seconds": diagnostics_context["totals"].get("mc_scoring", 0.0) - round_mc_start_total,
                    "evaluation_time_seconds": evaluation_time_seconds,
                    "total_round_time_seconds": time.perf_counter() - round_start_time,
                })
                if profiler is not None:
                    _round_train = diagnostics_context["totals"].get("training", 0.0) - round_training_start_total
                    _round_val = diagnostics_context["totals"].get("validation", 0.0) - round_validation_start_total
                    _round_mc = diagnostics_context["totals"].get("mc_scoring", 0.0) - round_mc_start_total
                    _round_eval = evaluation_time_seconds
                    _round_total = time.perf_counter() - round_start_time
                    _round_aug = sum(
                        float(row.get('total_seconds', 0.0))
                        for row in profiler.augmentations
                        if row.get('round') == i
                    )
                    _round_checkpoint = sum(
                        float(event.get("seconds", 0.0))
                        for event in profiler.events
                        if event.get("round") == i and event.get("name") in {"model_load"}
                    )
                    profiler.add_round({
                        "round": i,
                        "config_index": i,
                        "data_percentage": experiment_config.get("data_percentage"),
                        "training_time_seconds": _round_train,
                        "validation_time_seconds": _round_val,
                        "mc_scoring_time_seconds": _round_mc,
                        "evaluation_time_seconds": _round_eval,
                        "augmentation_time_seconds": _round_aug,
                        "checkpoint_io_seconds": _round_checkpoint,
                        "total_round_time_seconds": _round_total,
                    })
                    print(
                        f"[ROUND {i}] total={_round_total:.3f}s train={_round_train:.3f}s "
                        f"aug={_round_aug:.3f}s "
                        f"validation={_round_val:.3f}s mc={_round_mc:.3f}s"
                    )
                    profiler.write_outputs()

        persist_resume_state(i)

    # Print the summary of the experiment
    if verbose > 0:
        print("Finshed running all experiments.")
        print("Summary:")
        for i, config in enumerate(experiment_configs):
            print(f"Experiment {i}:")
            print(config)
            print("------------")

    # Print the summary of the experiment on validation dataset
    if verbose > 0 and eval_on_unlabeled_dataset:
        print("Finshed running all experiments on validation dataset.")
        print("Summary:")
        for i, config in enumerate(experiment_configs_val):
            print(f"Experiment {i}:")
            print(config)
            print("------------")

    # Print the summary of the experiment on unlabelled dataset
    if verbose > 0 and eval_on_unlabeled_dataset:
        print("Finshed running all experiments on unlabelled dataset.")
        print("Summary:")
        for i, config in enumerate(experiment_configs_unlabelled):
            print(f"Experiment {i}:")
            print(config)
            print("------------")

    # Save the summary of the experiment
    result_summary_path = os.path.join(working_directory, f"{current_time_string}_{file_tag}_results_summary.txt")
    result_summary_json = os.path.join(working_directory, f"{current_time_string}_{file_tag}_results_summary.json")
    with open(result_summary_path, 'w') as f:
        structured = pprint.pformat(experiment_configs, indent=4, sort_dicts=False)
        f.write(structured)
    # Save as JSON
    with open(result_summary_json, 'w') as f:
        structured = convert_experiment_configs(experiment_configs)
        json.dump(structured, f, indent=4)

    if verbose > 0:
        print("Saved results summary to ", result_summary_path)
        print("Saved results summary to ", result_summary_json)

    # Save the summary of the experiment for validation dataset
    result_summary_path = os.path.join(working_directory,
                                       f"{current_time_string}_{file_tag}_results_summary_validation.txt")
    result_summary_json = os.path.join(working_directory,
                                       f"{current_time_string}_{file_tag}_results_summary_validation.json")
    with open(result_summary_path, 'w') as f:
        structured = pprint.pformat(experiment_configs_val, indent=4, sort_dicts=False)
        f.write(structured)
    # Save as JSON
    with open(result_summary_json, 'w') as f:
        structured = convert_experiment_configs(experiment_configs_val)
        json.dump(structured, f, indent=4)

    if verbose > 0:
        print("Saved results summary to ", result_summary_path)
        print("Saved results summary to ", result_summary_json)

    # Save the summary of the experiment for unlabelled dataset
    if eval_on_unlabeled_dataset:
        result_summary_path = os.path.join(working_directory,
                                           f"{current_time_string}_{file_tag}_results_summary_unlabelled.txt")
        result_summary_json = os.path.join(working_directory,
                                           f"{current_time_string}_{file_tag}_results_summary_unlabelled.json")
        with open(result_summary_path, 'w') as f:
            structured = pprint.pformat(experiment_configs_unlabelled, indent=4, sort_dicts=False)
            f.write(structured)
        # Save as JSON
        with open(result_summary_json, 'w') as f:
            structured = convert_experiment_configs(experiment_configs_unlabelled)
            json.dump(structured, f, indent=4)

        if verbose > 0:
            print("Saved results summary to ", result_summary_path)
            print("Saved results summary to ", result_summary_json)

    if diagnostics_context is not None:
        from mc_sensitivity_test import sensitivity_io
        diagnostics_context["totals"]["runtime"] = time.perf_counter() - run_start_time
        final_metrics = {}
        if eval_on_unlabeled_dataset:
            for cfg in reversed(experiment_configs_unlabelled):
                if cfg.get("eval_results"):
                    final_metrics = cfg["eval_results"]
                    break
        else:
            for cfg in reversed(experiment_configs):
                if cfg.get("eval_results"):
                    final_metrics = cfg["eval_results"]
                    break
        sensitivity_io.save_experiment_summary(diagnostics_context, "completed", final_metrics=final_metrics)

    if leave_one_subject_out_cross_validation:
        return prepared_datasets['labelled']['har_users']
