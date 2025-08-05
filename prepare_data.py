# Prepares the data into train, val and test set
#
# 1. Normalises the data per skin/interaction type
# 2. Splits the data
# 3. Saves into train/val/test

import pickle
import os
import numpy as np
import random

# Seeding for reproducibility
random.seed(0)
np.random.seed(0)


def normalize(matrix, clip=False):
    shape = matrix.shape
    axes_to_scale = tuple(range(len(shape) - 1))

    median = np.median(matrix, axis=axes_to_scale, keepdims=True)
    q1 = np.percentile(matrix, 25, axis=axes_to_scale, keepdims=True)
    q3 = np.percentile(matrix, 75, axis=axes_to_scale, keepdims=True)
    iqr = q3 - q1

    # Avoid division by zero
    iqr[iqr == 0] = 1

    scaled_matrix = (matrix - median) / iqr

    if clip:
        lower_bound = np.percentile(scaled_matrix, 1)
        upper_bound = np.percentile(scaled_matrix, 93)

        # Replace out-of-bound values with 0
        scaled_matrix = np.where((scaled_matrix >= lower_bound) & (scaled_matrix <= upper_bound), scaled_matrix, 0)

    return scaled_matrix

skin_types = ['ecoflex-00-31', 'dragonskin-30']
interactions = ['pressing', 'precession', 'sliding']
total_time = {'pressing': 10, 'precession': 10, 'sliding': 30}
splits = {'pressing': 4, 'precession': 4, 'sliding': 12}
sampling_freq = 30


for skin in skin_types:
    for interaction_type in interactions:
        save_dir = os.path.join('datasets', 'wave_dataset', 'processed', skin, interaction_type)
        # Initialize empty lists to store data from all files
        fsr, ft, acc, action, label, stats = None, None, None, None, None, None
        process_files = sorted([f for f in os.listdir(save_dir) if f.endswith('.pickle')])
        if not process_files:
            print("🛠 No processed files found. Please run preprocess_dataset.py...")
        else:
            # Iterate through all pickle files in the directory
            for file in process_files:
                file_path = os.path.join(save_dir, file)
                with open(file_path, 'rb') as f:
                    db = pickle.load(f)

                # Convert to numpy arrays
                fsr_new = np.array(db['fsr'])
                ft_new = np.array(db['ft'])
                acc_new = np.array(db['acc'])
                action_new = np.array(db['action'])
                label_new = np.array(db['label'])
                contact_new = np.array([entry['contact'] for entry in db['stats'] if 'contact' in entry])
                # Initialize or concatenate
                if fsr is None:
                    fsr, ft, acc, action, label, contact = fsr_new, ft_new, acc_new, action_new, label_new, contact_new
                else:
                    try:
                        fsr = np.concatenate((fsr, fsr_new), axis=0)
                        ft = np.concatenate((ft, ft_new), axis=0)
                        acc = np.concatenate((acc, acc_new), axis=0)
                        action = np.concatenate((action, action_new), axis=0)
                        label = np.concatenate((label, label_new), axis=0)
                        contact = np.concatenate((contact, contact_new), axis=0)
                    except ValueError as e:
                        print(f"Skipping {file} due to shape mismatch: {e}")

            horizon = int(sampling_freq * total_time[interaction_type] / splits[interaction_type])
            mask = contact.astype(bool)
            # Apply the mask to filter the arrays for non-contact cases
            fsr = fsr[mask]
            ft = ft[mask]
            acc = acc[mask]
            acc = acc[:, :, :, :, None]
            action = action[mask]
            label = label[mask]

            print('Total Non-contact Cases Found for - ', skin, interaction_type, ' is ', 80-len(fsr))

            # Normalize
            fsr = normalize(fsr)
            force = normalize(ft[:, :, 0:3])
            torque = normalize(ft[:, :, 3:])
            acc = normalize(acc, True)

            pose = normalize(action[:, :, 0:3])
            orn = normalize(action[:, :, 3:])

            # Output containers
            fsr_train, fsr_val, fsr_test = [], [], []
            ft_train, ft_val, ft_test = [], [], []
            acc_train, acc_val, acc_test = [], [], []
            action_train, action_val, action_test = [], [], []
            label_train, label_val, label_test = [], [], []

            # For each trajectory
            for i in range(len(fsr)):
                split_count = splits[interaction_type]
                # Split in smaller chunks
                inds = np.linspace(0, total_time[interaction_type] * sampling_freq, splits[interaction_type] + 1).astype(int)

                # Random segment indices
                segment_ids = list(range(split_count))
                num_test = max(1, int(0.25 * split_count))
                test_js = random.sample(segment_ids, num_test)
                # Extract train set from remaining index
                train_js = [j for j in segment_ids if j not in test_js]

                num_val = max(1, int(0.5 * split_count))
                val_js = random.sample(segment_ids, num_val)

                for j in range(split_count):
                    start_idx = inds[j]
                    end_idx = inds[j + 1]
                    horizon = end_idx - start_idx

                    fsr_chunk = fsr[i, start_idx:end_idx]
                    ft_chunk = np.concatenate([force[i, start_idx:end_idx], torque[i, start_idx:end_idx]], axis=-1)
                    acc_chunk = acc[i, start_idx:end_idx]
                    action_chunk = np.concatenate([pose[i, start_idx:end_idx], orn[i, start_idx:end_idx]], axis=-1)
                    label_chunk = np.concatenate([
                        np.ones([horizon, 1]) * label[i, 0],
                        np.ones([horizon, 1]) * label[i, 1]
                    ], axis=-1)

                    if j in test_js:
                        fsr_test.append(fsr_chunk)
                        ft_test.append(ft_chunk)
                        acc_test.append(acc_chunk)
                        action_test.append(action_chunk)
                        label_test.append(label_chunk)
                    if j in val_js:
                        fsr_val.append(fsr_chunk)
                        ft_val.append(ft_chunk)
                        acc_val.append(acc_chunk)
                        action_val.append(action_chunk)
                        label_val.append(label_chunk)
                    if j in train_js:
                        fsr_train.append(fsr_chunk)
                        ft_train.append(ft_chunk)
                        acc_train.append(acc_chunk)
                        action_train.append(action_chunk)
                        label_train.append(label_chunk)

            # Save training set
            save_file_name = os.path.join(save_dir, 'training_eval.npz')
            np.savez(save_file_name,
                     fsr=np.array(fsr_train),
                     acc=np.array(acc_train),
                     ft=np.array(ft_train),
                     actions=action_train,
                     labels=np.array(label_train))
            print('Saved training set with size:', len(fsr_train))

            # Save validation set
            save_file_name = os.path.join(save_dir, 'validation_eval.npz')
            np.savez(save_file_name,
                     fsr=np.array(fsr_val),
                     acc=np.array(acc_val),
                     ft=np.array(ft_val),
                     actions=action_val,
                     labels=np.array(label_val))
            print('Saved validation set with size:', len(fsr_val))

            # Save test set
            save_file_name = os.path.join(save_dir, 'testing_eval.npz')
            np.savez(save_file_name,
                     fsr=np.array(fsr_test),
                     acc=np.array(acc_test),
                     ft=np.array(ft_test),
                     actions=action_test,
                     labels=np.array(label_test))
            print('Saved test set with size:', len(fsr_test))
