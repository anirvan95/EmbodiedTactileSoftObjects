#
# Preprocess the raw data
#
# 1. Filters accelerometer and FSR data.
# 2. Resamples data
# 3. Checks if sufficient contact was made
# 4. Save the processed data as a pickle file

import os
import copy
import h5py
import pickle
import numpy as np
from scipy.interpolate import interp1d, CubicSpline
from scipy.fft import fftn, ifftn, fftfreq
import matplotlib.pyplot as plt
from openpyxl import load_workbook
import torch
import imageio
import librosa
from utils.preprocess_utils import normalize_to_255, convert_angles, quaternion_to_euler


# Helper functions
def resample(data, timestamps, new_timestamps):
    # interpolation
    f = interp1d(timestamps, data, axis=0, kind='cubic')
    resampled_data = f(new_timestamps)
    return resampled_data


def resample_filt(data, timestamps, new_timestamps):
    resampled_data = [data[0]]
    prev_mean = data[0]

    # Iterate over each custom timestamp interval
    for i in range(1, len(new_timestamps)):
        # Define the start and end of the current interval
        start_time = new_timestamps[i - 1]
        end_time = new_timestamps[i]

        # Find indices where timestamps fall within the interval
        mask = (timestamps >= start_time) & (timestamps < end_time)

        # Extract values within the interval
        interval_values = data[mask]
        if len(interval_values) > 0:
            mean_value = np.mean(interval_values, axis=0)
            prev_mean = mean_value
        else:
            mean_value = prev_mean
        # Store the result
        resampled_data.append(mean_value)
    return np.array(resampled_data)


class PreprocessDataset(object):
    """
    Preprocessing class for the wave object dataset.
    """

    def __init__(self):
        self.base_dir = os.path.join('datasets', 'wave_dataset', 'raw')
        self.save_dir = os.path.join('datasets', 'wave_dataset', 'processed')

        self.num_objects = 5  # out of 32 objects
        self.scans = 16  # or trials
        self.generate_plots = True
        self.filt_acc = False
        self.filt_fsr = False
        self.save_length = 150  # will save 150 interactions in one file

        self.sampling_frequency = 30  # target sampling frequency to resample and maximum the LSTM can process
        self.spectrogram_frequency = 600  # downsample fs of acc data on which the spectrogram is computed
        self.n_fft = 128  # trying to balance frequency and time resolution

        self.skin_types = ['dragonskin-30'] #'ecoflex-00-31',
        self.interactions = ['pressing', 'precession', 'sliding']
        self.interaction_times = {'pressing': 10, 'precession': 10, 'sliding': 30}  # sec

        self.sliding_min_std_l2 = 0.05
        self.sliding_min_std_l1 = 0.3
        self.precession_min_std_l2 = 0.2
        self.precession_min_std_l1 = 0.5
        self.acc_cutoff = 1e-5

        self.fsr_rs = None
        self.ft_rs = None
        self.acc_spec_rs = None
        self.action_rs = None
        self.stats = None

        self.stats_torch = []
        self.fsr_data_torch = []
        self.acc_data_torch = []
        self.ft_data_torch = []
        self.action_data_torch = []
        self.label_data_torch = []

        # Load the object list, it is easier to remove unwanted objects like this, please keep this approach.
        file_path = os.path.join(self.base_dir, 'object_list.xlsx')
        workbook = load_workbook(filename=file_path)

        # Load a specific sheet by model type
        sheet = workbook['eval_set']

        self.object_labels = []
        self.object_names = []

        for row in sheet.iter_rows(min_row=2, max_row=self.num_objects + 1, values_only=True):
            self.object_labels.append(row[0])
            # Frequency, Amplitude, Stiffness
            object_name = 'f' + str(row[1]) + '_a' + str(row[2]) + '_s' + str(row[3]) + '_t' + str(row[4])
            self.object_names.append(object_name)

    def compute_hop_length(self):
        hop_length = self.spectrogram_frequency // self.sampling_frequency
        return max(1, int(round(hop_length)))

    def filter_fsr(self, fsr_data, cut_off_l, cut_off_h):
        # Flatten the data
        fsr_data_flat = np.reshape(fsr_data, [len(fsr_data) * 16 * 16])
        min_threshold = np.percentile(fsr_data_flat, cut_off_l)
        min_inliers = fsr_data_flat[fsr_data_flat >= min_threshold]
        min_outliers = fsr_data_flat[fsr_data_flat < min_threshold]
        # Compute min_scale
        if len(min_outliers) > 0:
            min_scale = np.min(min_inliers) / np.min(min_outliers)
        else:
            min_scale = 1

        max_threshold = np.percentile(fsr_data_flat, cut_off_h)
        max_inliers = fsr_data_flat[fsr_data_flat <= max_threshold]
        max_outliers = fsr_data_flat[fsr_data_flat > max_threshold]
        if len(max_outliers) > 0:
            max_scale = np.max(max_inliers) / np.max(max_outliers)
        else:
            max_scale = 1

        fsr_data_scaled = []
        for i in range(len(fsr_data_flat)):
            if fsr_data_flat[i] < min_threshold:
                fsr_data_flat[i] *= min_scale
            elif fsr_data_flat[i] > max_threshold:
                fsr_data_flat[i] *= max_scale
            fsr_data_scaled.append(fsr_data_flat[i])

        # Rescale to original size
        fsr_data_scaled = np.array(fsr_data_scaled)
        fsr_data_scaled = np.reshape(fsr_data_scaled, [len(fsr_data), 16, 16])

        return fsr_data_scaled

    def filtering_acc(self, acc_data):
        acc_data = np.reshape(acc_data, [len(acc_data), 4 * 4 * 3])
        std_acc = np.std(acc_data, axis=0)
        # Filter out the inactive data where std is too low
        active_acc_data = acc_data[:, std_acc > 1e-4]

        fft_coeffs_active = fftn(active_acc_data, axes=[0])
        fft_coeffs = fftn(acc_data, axes=[0])

        freqs = fftfreq(n=active_acc_data.shape[0], d=1 / self.sampling_frequency)
        magnitude = np.abs(fft_coeffs_active)
        outlier_freq = np.abs(fft_coeffs_active[magnitude <= np.percentile(magnitude, 99.5)])
        cutoff_freq = np.max(outlier_freq)
        # print('Cutoff frequency', cutoff_freq)
        fft_coeffs[np.abs(freqs) > cutoff_freq] = 0
        # print(fft_coeffs.shape)
        # Inverse FFT to get the denoised signal
        denoised_acc = ifftn(fft_coeffs, axes=[0])
        incorrect_inx = std_acc > 1e-1
        denoised_acc = np.real(denoised_acc)
        filt_acc_data = np.reshape(denoised_acc, [len(acc_data), 4, 4, 3])

        return filt_acc_data

    def process_fsr_msg(self, eskin_timestamp, fsr_arr, acc_arr, t_start, t_end):
        start_idx = -1
        end_idx = -1
        for i in range(len(eskin_timestamp)):
            if start_idx == -1 and eskin_timestamp[i] > t_start:
                start_idx = i
            if end_idx == -1 and eskin_timestamp[i] > t_end:
                end_idx = i
                break

        fsr_ts = eskin_timestamp[start_idx:end_idx]
        fsr_ts = (fsr_ts - t_start) * 10 ** -9

        fsr_layer_1 = fsr_arr[start_idx:end_idx, :, :, 0]
        fsr_layer_2 = fsr_arr[start_idx:end_idx, :, :, 1]
        fsr_layer_2[:, 2:4, :] = fsr_layer_2[:, 2:4, :] * 0.01  # Bug in the sensor

        if self.filt_fsr:
            # Filter the FSR via scaling
            fsr_layer_1 = self.filter_fsr(fsr_layer_1, 1, 99.9)
            fsr_layer_2 = self.filter_fsr(fsr_layer_2, 1, 99.0)

        fsr_data = np.concatenate((fsr_layer_1[:, :, :, None], fsr_layer_2[:, :, :, None]), axis=-1)

        acc_data = acc_arr[start_idx:end_idx] / 16000

        return fsr_ts, fsr_data, acc_data

    def process_ft_msg(self, ft_timestamp, ft_arr, t_start, t_end):
        start_idx = -1
        end_idx = -1
        for i in range(len(ft_timestamp)):
            if start_idx == -1 and int(ft_timestamp[i]) > t_start:
                start_idx = i
            if end_idx == -1 and int(ft_timestamp[i]) > t_end:
                end_idx = i
                break

        ft_ts = ft_timestamp[start_idx:end_idx]
        ft_ts = (ft_ts - t_start) * 10 ** -9

        ft_data = ft_arr[start_idx:end_idx]

        return ft_ts, ft_data

    def compute_interaction_statistics(self, interaction):
        fsr_data = copy.deepcopy(self.fsr_rs)
        mean_l1 = fsr_data[:, :, :, 0].mean(axis=(1, 2))
        mean_l2 = fsr_data[:, :, :, 1].mean(axis=(1, 2))
        std_l1 = np.std(mean_l1)
        std_l2 = np.std(mean_l2)
        min_l1 = np.min(mean_l1)
        min_l2 = np.min(mean_l2)
        max_l1 = np.max(mean_l1)
        max_l2 = np.max(mean_l2)

        if interaction == 'pressing' or interaction == 'precession':
            if std_l1 < self.precession_min_std_l1 and std_l2 < self.precession_min_std_l2:
                print('Attention non contact case !! ')
                contact = False
            else:
                contact = True
        elif interaction == 'sliding':
            if std_l1 < self.sliding_min_std_l1 and std_l2 < self.sliding_min_std_l2:
                print('Attention non contact case !! ')
                contact = False
            else:
                contact = True

        inter_stats = {'mean_l1': mean_l1, 'mean_l2': mean_l2, 'std_l1': std_l1, 'std_l2': std_l2, 'max_l1': max_l1,
                       'min_l1': min_l1, 'max_l2': max_l2, 'min_l2': min_l2, 'contact': contact}

        return inter_stats

    def plotter(self, soft_object, scan, interaction):
        dump_path = os.path.join(self.dump_dir, interaction, soft_object)
        if not os.path.exists(dump_path):
            os.makedirs(dump_path)

        fsr_rs = copy.deepcopy(self.fsr_rs)
        action_rs = copy.deepcopy(self.action_rs)
        ft_rs = copy.deepcopy(self.ft_rs)
        acc_spec_rs = copy.deepcopy(self.acc_spec_rs)

        mean_fsr_data_0 = fsr_rs[:, :, :, 0]
        mean_fsr_data_1 = fsr_rs[:, :, :, 1]

        mean_fsr_data_0 = mean_fsr_data_0.reshape(len(mean_fsr_data_0), 256)
        mean_fsr_data_0 = np.mean(mean_fsr_data_0, axis=-1)

        mean_fsr_data_1 = mean_fsr_data_1.reshape(len(mean_fsr_data_1), 256)
        mean_fsr_data_1 = np.mean(mean_fsr_data_1, axis=-1)

        fig, ax = plt.subplots(2, 4, figsize=(20, 12))
        ax[0, 0].plot(self.target_ts, action_rs[:, 0], '.r', label='Pose x')
        ax[0, 0].plot(self.target_ts, action_rs[:, 1], '.g', label='Pose y')
        ax[0, 0].plot(self.target_ts, action_rs[:, 2], '.b', label='Pose z')

        ax[0, 1].plot(self.target_ts, convert_angles(action_rs[:, 3]), '-m', label='Theta x')
        ax[0, 1].plot(self.target_ts, convert_angles(action_rs[:, 4]), '-k', label='Theta y')
        ax[0, 1].plot(self.target_ts, convert_angles(action_rs[:, 5]), '-c', label='Theta z')

        ax[1, 0].plot(self.target_ts, mean_fsr_data_0, '.r', label='mean FSR Layer 1')
        ax[1, 0].plot(self.target_ts, mean_fsr_data_1, '.m', label='mean FSR Layer 2')

        fsr_l1_flat = fsr_rs[:, :, :, 0].reshape(self.sampling_frequency * self.interaction_times[interaction], 16 * 16)
        fsr_l2_flat = fsr_rs[:, :, :, 1].reshape(self.sampling_frequency * self.interaction_times[interaction], 16 * 16)

        ax[1, 1].plot(self.target_ts, fsr_l1_flat, label='FSR Layer 1')
        ax[1, 2].plot(self.target_ts, fsr_l2_flat, label='FSR Layer 2')

        ax[0, 2].plot(self.target_ts, ft_rs[:, 0], 'r', label='Norm Force X')
        ax[0, 2].plot(self.target_ts, ft_rs[:, 1], 'g', label='Norm Force Y')
        ax[0, 2].plot(self.target_ts, ft_rs[:, 2], 'b', label='Norm Force Z')

        ax[0, 3].plot(self.target_ts, ft_rs[:, 3], 'c', label='Norm Torque X')
        ax[0, 3].plot(self.target_ts, ft_rs[:, 4], 'm', label='Norm Torque Y')
        ax[0, 3].plot(self.target_ts, ft_rs[:, 5], 'k', label='Norm Torque Z')

        y_value = 1 if self.stats['contact'] else 0
        ax[1, 3].plot(self.target_ts, [y_value] * len(self.target_ts), 'r', label='Contact')

        fig.suptitle(interaction)
        plt.tight_layout()
        plt.savefig(dump_path + '/scan_' + str(scan) + '.png', dpi=100)
        plt.close()

        # A GIF for the fsr data
        fsr_vid = np.concatenate(
            [normalize_to_255(-fsr_rs[:, :, :, 0]), normalize_to_255(-fsr_rs[:, :, :, 1])],
            axis=-1)
        gif_file_name = dump_path + '/scan-' + str(scan) + '-fsr.gif'
        imageio.mimsave(gif_file_name, fsr_vid, fps=self.sampling_frequency)

        # A GIF for the accelerometer spectrogram
        normalized_acc = normalize_to_255(acc_spec_rs)
        gif_file_name = dump_path + '/scan-' + str(scan) + '-acc.gif'
        imageio.mimsave(gif_file_name, normalized_acc, fps=self.sampling_frequency)

    def save_records(self, skin, interaction_type):
        db_save_dir = os.path.join(self.save_dir, skin, interaction_type)
        os.makedirs(db_save_dir, exist_ok=True)
        save_file = os.path.join(db_save_dir, 'dataset_' + str(self.record_index) + '.pickle')

        save_db = {'fsr': self.fsr_data_torch, 'ft': self.ft_data_torch, 'acc': self.acc_data_torch,
                   'action': self.action_data_torch, 'label': self.label_data_torch, 'stats': self.stats_torch}
        try:
            with open(save_file, 'wb') as f:
                pickle.dump(save_db, f)

            print('Saved records - ', self.record_index)
            self.record_index += 1
            # Empty the lists
            self.stats_torch.clear()
            self.fsr_data_torch.clear()
            self.acc_data_torch.clear()
            self.ft_data_torch.clear()
            self.action_data_torch.clear()
            self.label_data_torch.clear()
        except Exception as e:
            print(f"Error saving data: {e}")

    def process_dataset(self):
        for skin in self.skin_types:
            for interaction_type in self.interactions:
                self.dump_dir = os.path.join('dump', 'preprocess', skin)
                self.record_index = 1  # new index for new interaction type and object

                for obj_label, soft_object in enumerate(self.object_names):

                    self.fsr_rs = None
                    self.ft_rs = None
                    self.acc_spec_rs = None
                    self.action_rs = None
                    self.stats = None

                    print(
                        " ########################################################################################################### ")
                    print("Current preparing for object - ", soft_object, ' skin type ', skin, ' interaction type ',
                          interaction_type)
                    for scan in range(0, self.scans):
                        print('Current processing scan:', scan)
                        h5_path = os.path.join(self.base_dir, skin, soft_object, soft_object + '_' + str(scan) + '.h5')

                        # ############################################# Load Object Data #############################################
                        with h5py.File(h5_path, 'r') as f:
                            eskin_timestamp = f['eskin_timestamp'][:]
                            fsr_arr = f['fsr'][:]
                            acc_arr = f['acc'][:]

                            ft_timestamp = f['ft_timestamp'][:]
                            ft_arr = f['ft'][:]

                            cmd_pressing_timestamp = f['cmd_pressing_timestamp'][:]
                            action_pressing = f['action_pressing'][:]
                            action_pressing_timestamp = f['action_pressing_timestamp'][:]

                            cmd_precession_timestamp = f['cmd_precision_timestamp'][
                                                       :]  # original keys have typo in name
                            action_precession = f['action_precision'][:]
                            action_precession_timestamp = f['action_precision_timestamp'][:]

                            cmd_sliding_timestamp = f['action_slipping_timestamp'][:]
                            action_sliding = f['action_slipping'][:]
                            action_sliding_timestamp = f['action_slipping_timestamp'][:]

                        # ############################################# Process Pre-Contact Data ##########################################
                        pre_contact_ts = cmd_pressing_timestamp[0] - 0.5 * (10 ** 9)
                        pre_contact_te = cmd_pressing_timestamp[0]
                        init_fsr_ts, init_fsr_data, init_acc_data = self.process_fsr_msg(eskin_timestamp, fsr_arr,
                                                                                         acc_arr, pre_contact_ts,
                                                                                         pre_contact_te)
                        init_ft_ts, init_ft_data = self.process_ft_msg(ft_timestamp, ft_arr, pre_contact_ts,
                                                                       pre_contact_te)
                        ts = 0
                        te = 0
                        if interaction_type == 'pressing':
                            ts = cmd_pressing_timestamp[0]
                            te = cmd_pressing_timestamp[-1]
                            act_ts = (action_pressing_timestamp - ts) * 10 ** -9
                            action = np.concatenate(
                                [action_pressing[:, 0:3], quaternion_to_euler(action_pressing[:, 6:])], axis=-1)
                        elif interaction_type == 'precession':
                            ts = cmd_precession_timestamp[0]
                            te = cmd_precession_timestamp[-1]
                            act_ts = (action_precession_timestamp - ts) * 10 ** -9
                            action = np.concatenate(
                                [action_precession[:, 0:3], quaternion_to_euler(action_precession[:, 6:])], axis=-1)
                        elif interaction_type == 'sliding':
                            ts = cmd_sliding_timestamp[0]
                            te = cmd_sliding_timestamp[-1]
                            act_ts = (action_sliding_timestamp - ts) * 10 ** -9
                            action = np.concatenate(
                                [action_sliding[:, 0:3], quaternion_to_euler(action_sliding[:, 6:])], axis=-1)

                        # Process interaction specific data
                        fsr_ts, fsr_data, acc_data = self.process_fsr_msg(eskin_timestamp, fsr_arr, acc_arr, ts, te)
                        ft_ts, ft_data = self.process_ft_msg(ft_timestamp, ft_arr, ts, te)

                        # Calibration & Filtering
                        mean_init_fsr = np.mean(init_fsr_data, axis=0)
                        mean_init_acc = np.mean(init_acc_data, axis=0)
                        mean_init_ft = np.mean(init_ft_data, axis=0)
                        fsr_data = fsr_data - mean_init_fsr[None, :, :, :]
                        acc_data = acc_data - mean_init_acc[None, :, :, :]
                        ft_data = ft_data - mean_init_ft[None, :]

                        # Compute spectrogram for all accelerometer signals
                        target_ts_spec = np.arange(0, self.interaction_times[interaction_type],
                                                   1 / self.spectrogram_frequency)
                        acc_rs = resample_filt(acc_data, fsr_ts, target_ts_spec)
                        acc_data = np.zeros(
                            [self.interaction_times[interaction_type] * self.sampling_frequency, 28, 28])

                        for i in range(0, 4):
                            for j in range(0, 4):
                                data = np.sqrt(
                                    acc_rs[:, i, j, 0] ** 2 + acc_rs[:, i, j, 1] ** 2 + acc_rs[:, i, j, 2] ** 2)
                                if np.std(data) > self.acc_cutoff:
                                    spec_out = librosa.power_to_db(
                                        librosa.feature.melspectrogram(y=data, sr=self.spectrogram_frequency, n_fft=128,
                                                                       hop_length=self.compute_hop_length(),
                                                                       n_mels=49), ref=np.max)
                                    spec_out = spec_out.T
                                    spec_out = spec_out[
                                               :self.interaction_times[interaction_type] * self.sampling_frequency,
                                               :]  # trim
                                    spec_out = spec_out.reshape(
                                        self.interaction_times[interaction_type] * self.sampling_frequency, 7, 7)
                                    spec_out = np.transpose(spec_out, (0, 2, 1))
                                    acc_data[:, i * 7:(i + 1) * 7, j * 7:(j + 1) * 7] = spec_out

                        self.acc_spec_rs = copy.deepcopy(acc_data)
                        # Resampling technique with mean filtering
                        self.target_ts = np.arange(0, self.interaction_times[interaction_type],
                                                   1 / self.sampling_frequency)

                        self.action_rs = resample_filt(action, act_ts, self.target_ts)
                        self.fsr_rs = resample_filt(fsr_data, fsr_ts, self.target_ts)
                        self.ft_rs = resample_filt(ft_data, ft_ts, self.target_ts)

                        # Compute statistics to evaluate if sufficient contact was made during interaction, is processed later
                        self.stats = self.compute_interaction_statistics(interaction_type)

                        self.stats_torch.append(self.stats)
                        self.fsr_data_torch.append(self.fsr_rs)
                        self.acc_data_torch.append(self.acc_spec_rs)
                        self.ft_data_torch.append(self.ft_rs)
                        self.action_data_torch.append(self.action_rs)
                        self.label_data_torch.append([obj_label, scan])

                        if len(self.fsr_data_torch) >= self.save_length:
                            self.save_records(skin, interaction_type)

                        if self.generate_plots:
                            self.plotter(soft_object, scan, interaction_type)

                # Save remaining files
                if len(self.fsr_data_torch) > 0:
                    self.save_records(skin, interaction_type)


if __name__ == '__main__':
    runnner = PreprocessDataset()
    runnner.process_dataset()
