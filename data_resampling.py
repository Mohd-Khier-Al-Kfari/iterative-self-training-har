import numpy as np
from scipy.signal import resample
import pandas as pd
from scipy.interpolate import interp1d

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

def set_time_as_index(time_series_data, old_sampling_rate_ms):
    """
    Set the 'time' column as the index for the given time_series_data.

    Parameters:
    - time_series_data (pd.DataFrame): The original time_series_data containing a 'time' column.

    Returns:
    - pd.DataFrame: The time_series_data with the 'time' column set as the index and sorted.
    """
    """
    # Convert 'time' column to datetime format
    if 'time' in time_series_data:
        # time_series_data['time'] = pd.to_datetime(time_series_data['time'].dt.to_pydatetime())
        # time_series_data['time'] = time_series_data['time'].dt.to_pydatetime()
        start_date = time_series_data['time'].iloc[0]
    else:
        # Set the start date for the time index
        start_date = '2019-01-01'
    
    """

    # Set the start date for the time index
    start_date = '2019-01-01'

    # Create a time index with a frequency of 50 Hz based on the length of the existing time_series_data
    time_index = pd.date_range(start=start_date, periods=len(time_series_data), freq=f'{old_sampling_rate_ms:.0f}ms')

    # Add the time index to the existing time_series_data
    time_series_data['pseudo_time'] = time_index

    # Set the 'time' column as the index for the time_series_data
    time_series_data.set_index('pseudo_time', inplace=True)

    return time_series_data

def resampling(time_series_data, old_sampling_rate, new_sampling_rate, kind="cubic"):
    """
    Resamples time series data while preserving the original order of data points.

    :param time_series_data: Pandas DataFrame with time series data.
    :param old_sampling_rate: Original sampling rate.
    :param new_sampling_rate: Desired new sampling rate.
    :param kind: Interpolation type (e.g., "cubic", "linear").
    :return: Resampled Pandas DataFrame.
    """

    if "user-id" not in time_series_data.columns:
        time_series_data["user-id"] = 0

    if "label" not in time_series_data.columns:
        time_series_data["label"] = 0

    resampled_data_list = []

    # Create a new index for interpolation
    original_indices = np.arange(len(time_series_data))
    new_indices = np.arange(0, len(time_series_data), old_sampling_rate / new_sampling_rate)
    new_indices = new_indices[new_indices <= original_indices[-1]]  # Ensure valid indices

    # Resample all numeric columns while preserving the order
    resampled_data = pd.DataFrame()

    axes = {'x', 'y', 'z'}
    all_axis_cols = [c for c in time_series_data.columns if any(f'_{ax}' in c for ax in axes)]

    for column in all_axis_cols:
        if column in time_series_data.columns:
            try:
                interpolate = interp1d(original_indices, time_series_data[column], kind=kind)
                resampled_data[column] = interpolate(new_indices)
            except Exception:
                resampled_data[column] = time_series_data[column]  # Keep original if interpolation fails

    # Maintain order of non-numeric columns
    resampled_data["label"] = time_series_data["label"].iloc[new_indices.astype(int)].values
    resampled_data["user-id"] = time_series_data["user-id"].iloc[new_indices.astype(int)].values

    return resampled_data

def resample_data(time_series_data, old_sampling_rate, new_sampling_rate):
    """
    Resamples time series data to a new sampling rate using linear interpolation.

    Parameters:
    - time_series_data (pd.DataFrame): Original time series data with columns including timestamp, x-axis, y-axis,
      z-axis, user-id, and label (optional).
    - old_sampling_rate (float): The original sampling rate of the time series data in Hz.
    - new_sampling_rate (float): The desired sampling rate for resampling the data in Hz.

    Returns:
    - pd.DataFrame: Resampled time series data with the specified new sampling rate.

    Notes:
    - If old_sampling_rate is equal to new_sampling_rate, no resampling is performed, and the original data is returned.

    The function resamples the time series data to the new sampling rate using linear interpolation for acceleration
     values (x-axis, y-axis, z-axis).
    If 'label' or 'user-id' column is present in the original data, it is also resampled using forward fill method.

    """

    if old_sampling_rate == new_sampling_rate:
        print("Old sampling rate and new sampling rate are the same. No resampling performed.")
        return time_series_data

    else:
        print(f"Resample data to {new_sampling_rate} Hz.")
        resampled_data = resampling(time_series_data, old_sampling_rate, new_sampling_rate, kind="cubic")

        return resampled_data
        """
        # Calculate the old dataset frequency
        # old_sampling_rate = 1 / time_series_data['time'].diff().median().total_seconds()
        old_sampling_rate_ms = ((1 / old_sampling_rate) * 1000)

        # Calculate the new frequency in milliseconds
        new_sampling_rate_ms = ((1 / new_sampling_rate) * 1000)

        # Set time as the index for the time_series_data
        time_series_data = set_time_as_index(time_series_data, old_sampling_rate_ms)
        #time_series_data = set_time_as_index(time_series_data, int(old_sampling_rate_ms))

        """
        """
        try:
            # Group by the new frequency and calculate the mean for specified columns
            time_series_data = time_series_data.groupby(pd.Grouper(freq=str(new_sampling_rate_ms) + "ms")).agg(
                {'x-axis': 'mean', 'y-axis': 'mean', 'z-axis': 'mean', 'user-id': "max", 'label': "max"})
        except:
            time_series_data = time_series_data.groupby(pd.Grouper(freq=str(new_sampling_rate_ms) + "ms")).agg(
                {'x-axis': 'mean', 'y-axis': 'mean', 'z-axis': 'mean'})



        if old_sampling_rate > new_sampling_rate:
            # Downsampling
            try:
                # Group by the new frequency and calculate the mean for specified columns
                time_series_data = time_series_data.groupby(pd.Grouper(freq=str(new_sampling_rate_ms) + "ms")).agg(
                    {'x-axis': 'mean', 'y-axis': 'mean', 'z-axis': 'mean', 'user-id': "max", 'label': "max"})
            except:
                time_series_data = time_series_data.groupby(pd.Grouper(freq=str(new_sampling_rate_ms) + "ms")).agg(
                    {'x-axis': 'mean', 'y-axis': 'mean', 'z-axis': 'mean'})

            #print(f"Data downsampled from {old_sampling_rate} Hz to {new_sampling_rate} Hz.")

        else:
            # Upsampling
            time_series_data = time_series_data.resample(f'{new_sampling_rate_ms}ms').interpolate()

            #print(f"Data upsampled from {old_sampling_rate} Hz to {new_sampling_rate} Hz.")


        # Interpolate missing values
        time_series_data[["x-axis", "y-axis", "z-axis"]] = time_series_data[
            ["x-axis", "y-axis", "z-axis"]].interpolate()

        # Forward fill non-numeric columns
        try:
            time_series_data[["user-id", 'label']] = time_series_data[["user-id", 'label']].ffill()

        except:
            pass
 
 
        cubic_up = pd.DataFrame()
        cubic_up[['x-axis', 'y-axis', 'z-axis']] = time_series_data[['x-axis', 'y-axis', 'z-axis']].resample(
            str(new_sampling_rate_ms) + "ms").interpolate(method="cubic")
        cubic_up[["user-id", 'label']] = time_series_data[["user-id", 'label']].resample(
            str(new_sampling_rate_ms) + "ms").max()
        """
        """
        # Resampling using linear interpolation because it is more realistic as the human motion acceleration is linear,
        # and it is less computational effort
        resampled_data = pd.DataFrame()

        # Polynomial interpolate for resampling
        resampled_data[['x-axis', 'y-axis', 'z-axis']] = time_series_data[['x-axis', 'y-axis', 'z-axis']]\
            .resample(f'{new_sampling_rate_ms:.0f}ms').interpolate(method='slinear')#interpolate(method='polynomial', order=5)

        # Interpolate any existing nan
        resampled_data = resampled_data.interpolate(method='linear')

        if 'label' in time_series_data.columns:
            resampled_data[['label']] = time_series_data[['label']].resample(f'{new_sampling_rate_ms:.0f}ms').ffill()

        if "user-id" in time_series_data.columns:
            resampled_data[["user-id"]] = time_series_data[["user-id"]].resample(f'{new_sampling_rate_ms:.0f}ms').ffill()

        return resampled_data
        """