import os
import numpy as np
import random
import distinctipy
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV
from matplotlib.ticker import FormatStrFormatter
import matplotlib
from openpyxl import load_workbook
import joblib


# Set the seed for reproducibility
random.seed(0)
np.random.seed(0)  # For numpy-bias
colors = distinctipy.get_colors(32)

# Load the dataset for labels
file_path = "datasets/wave_dataset/raw/object_list.xlsx"
# Load workbook and sheet
workbook = load_workbook(filename=file_path)
sheet = workbook["whole_set"]
# Parse the sheet into a dictionary
data_dict = {}  # Object Label → List of (Frequency, Amplitude, Stiffness, Top)

for row in sheet.iter_rows(min_row=2, max_row=32 + 1, values_only=True):
    obj_label = row[0]
    data_dict[obj_label] = []
    freq = row[1] / 70
    amp = row[2] / 40
    stiff = row[3] / 120
    top = row[4]
    data_dict[obj_label] = (freq, amp, stiff, top)

# --- Hyperparameters ---
gamma = 0.65  # RBF kernel parameter
alpha = 1  # Regularization parameter for Kernel Ridge Regression
num_samples = 100  # Number of samples per time step
num_time_steps = 75
num_gaussian_dims = 16

skin_types = ['ecoflex-00-31']
interactions = ['precession']
modality_conditions = ['fsr_tb']   # change modality type

for skin_type in skin_types:
    for interaction in interactions:
        for condition in modality_conditions:
            # Load the model output
            model_out_path = os.path.join('results', skin_type, interaction, condition, 'output.npz')
            data = np.load(model_out_path)

            # Access the arrays from the .npz files
            y_params = data['y_params']
            z_params = data['z_params']
            labels_test = data['labels_test']

            gt_tac_labels = [] # GT labels of the soft objects
            for i in range(labels_test.shape[0]):
                gt_tac_labels.append(np.array(data_dict[labels_test[i, -1, 0]]))

            gt_tac_labels = np.array(gt_tac_labels)
            tac_y_kernel_pls = KernelRidge(kernel='rbf', alpha=alpha, gamma=gamma)
            tac_y_kernel_pls.fit(y_params[:, -1, :, 0], gt_tac_labels)

            global_error_y_tac = []
            global_label_test = []

            # Process each interaction
            for obj_ind in range(labels_test.shape[0]):
                print('Regressing- ', obj_ind, ' / ' + str(labels_test.shape[0]), ' test cases')
                y_mu = y_params[obj_ind, :, :, 0]
                y_sigma = np.exp(y_params[obj_ind, :, :, 1])

                # Sample for all time steps at once: shape (time, samples, dim)
                y_samples = np.random.normal(y_mu[:, None, :], y_sigma[:, None, :],
                                             size=(num_time_steps - 1, num_samples, y_mu.shape[1]))

                # Reshape for batch regression
                y_samples_flat = y_samples.reshape(-1, y_mu.shape[1])

                # Predict
                y_preds = tac_y_kernel_pls.predict(y_samples_flat).reshape(num_time_steps - 1, num_samples, -1)

                # Compute mean and variance
                y_mean = y_preds.mean(axis=1)
                y_var = y_preds.var(axis=1)

                # Combine into parameter arrays
                trans_tac_y_params = np.stack([y_mean, y_var], axis=-1)

                gt_tac_labels_hor = np.tile(gt_tac_labels[obj_ind, :], (trans_tac_y_params.shape[0], 1))

                global_error_y_tac.append((trans_tac_y_params[:, :, 0] - gt_tac_labels_hor) ** 2)
                global_label_test.append(labels_test[obj_ind])

            global_error_y_tac = np.array(global_error_y_tac)
            np.save(os.path.join('results', skin_type, interaction, condition, 'global_error_tac_y.npy'), global_error_y_tac)




