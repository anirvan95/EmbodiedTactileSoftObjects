import os
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

tac_properties = ['Spatial Frequency', 'Amplitude', 'Stiffness', 'Heterogeneity']

try:
    precession_y_acc = np.load(os.path.join('results', 'ecoflex-00-31', 'precession', "acc", "global_error_tac_y.npy"))
    precession_y_fsr_tb = np.load(os.path.join('results', 'ecoflex-00-31', 'precession', "fsr_tb", "global_error_tac_y.npy"))
    precession_y_multi_l = np.load(os.path.join('results', 'ecoflex-00-31', 'precession', "multi_l", "global_error_tac_y.npy"))
except FileNotFoundError as e:
    print("❗ Some result files are missing.")
    print("💡 Please run `evaluate_regression.py` first to generate the regression output.")
    print(f"Missing file: {e.filename}")
    exit(1)

target_outputs = [precession_y_acc, precession_y_fsr_tb, precession_y_multi_l]

methods_label = [r'ACC', r'$\textnormal{FSR}_{tb}$', r'MULTI-L']
methods_color = [mcolors.CSS4_COLORS["darkred"], mcolors.CSS4_COLORS["cyan"], mcolors.CSS4_COLORS["mediumblue"]]

time_s = np.linspace(0, 2.5, 75)
time_s = time_s[:-1]
fig, ax = plt.subplots(1, 4, figsize=[20, 12])

for i, data in enumerate(target_outputs):
    mean_error = np.mean(data, axis=0)
    std_error = np.std(data, axis=0)
    for param in range(0, len(tac_properties)):
        ax[param].plot(time_s, mean_error[:, param], color=methods_color[i], label=methods_label[i], linewidth=1.5, linestyle='solid')
        ax[param].fill_between(time_s, mean_error[:, param] - std_error[:, param]/10,
                                    mean_error[:, param] + std_error[:, param]/10, color=methods_color[i], alpha=0.1)
        ax[param].set_title(tac_properties[param])
        ax[param].set_xlabel('Time (s)')

ax[0].set_ylabel("NMSE")
plt.show()