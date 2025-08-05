# Generates the umap plot for a particular condition
import os
import numpy as np
import random
import distinctipy
import umap
import matplotlib.pyplot as plt

# Set the seed for reproducibility
random.seed(0)
np.random.seed(0)  # For numpy-bas
colors = distinctipy.get_colors(32)

skin_types = ['ecoflex-00-31']
interactions = ['precession']
modality_conditions = ['multi_l'] # change modality type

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

            # Select the last time stamp
            features_np = np.concatenate([y_params[:, -1, :, 0], z_params[:, -1, :, 0]], axis=-1)
            labels_np = labels_test[:, -1, 0]

            # Generate color for each object
            color_vals = []

            for i in range(0, len(labels_np)):
                col = colors[int(labels_np[i])]
                color_vals.append(np.array([col[0], col[1], col[2]]))

            y_embedded = umap.UMAP(n_components=3, min_dist=0.2, n_neighbors=450, random_state=0).fit_transform(features_np)

            fig = plt.figure(figsize=(20, 20))
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(y_embedded[:, 0], y_embedded[:, 1], y_embedded[:, 2], c=color_vals, s=75)
            ax.view_init(elev=30, azim=45)
            ax.grid(True, alpha=0.01)

            # Compute ticks: round(min, median, max) to integers
            xticks = [int(round(np.min(y_embedded[:, 0]))),
                      int(round(np.max(y_embedded[:, 0])))]

            yticks = [int(round(np.min(y_embedded[:, 1]))),
                      int(round(np.max(y_embedded[:, 1])))]

            zticks = [int(round(np.min(y_embedded[:, 2]))),
                      int(round(np.max(y_embedded[:, 2])))]

            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.set_zticks(zticks)

            ax.tick_params(axis='both', labelsize=20, length=15, width=3)
            ax.tick_params(axis='z', labelsize=20, length=15, width=3)

            plt.show()
