# Generates the distance plot for a particular condition
import os
import numpy as np
from scipy.spatial.distance import pdist, squareform
import seaborn as sns
import matplotlib.pyplot as plt


def compute_distances(features, labels, distance_type='euclidean'):
    unique_classes = np.unique(labels)

    # Initialize the distance matrix
    distance_matrix = np.zeros((len(unique_classes), len(unique_classes)))

    # Compute intra-class distances
    for i, cls in enumerate(unique_classes):
        class_indices = np.where(labels == cls)[0]
        class_features = features[class_indices]

        if len(class_features) > 1:  # Ensure there are at least 2 samples
            distances = pdist(class_features, metric=distance_type)  # Pairwise distances
            intra_class_distance = np.mean(distances)  # Average intra-class distance
            distance_matrix[i, i] = intra_class_distance

    # Compute inter-class distances
    for i in range(len(unique_classes)):
        for j in range(i + 1, len(unique_classes)):
            class_i_features = features[labels == unique_classes[i]]
            class_j_features = features[labels == unique_classes[j]]

            # Compute pairwise distances between the two classes
            distances = pdist(np.vstack([class_i_features, class_j_features]), metric=distance_type)
            inter_class_distance = np.mean(distances)  # Average inter-class distance
            distance_matrix[i, j] = inter_class_distance
            distance_matrix[j, i] = inter_class_distance  # Symmetric matrix

    return distance_matrix, unique_classes

skin_types = ['ecoflex-00-31']
interactions = ['precession']
modality_conditions = ['acc'] # change modality type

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

            distance_matrix, unique_classes = compute_distances(features_np, labels_np, distance_type='euclidean')
            distance_matrix = distance_matrix / np.max(distance_matrix)

            unique_classes = unique_classes.astype(np.int32)
            plt.figure(figsize=(12, 12))
            heatmap = sns.heatmap(distance_matrix, annot=False, cmap='coolwarm', xticklabels=unique_classes,
                                  yticklabels=unique_classes, cbar=True)
            # Get number of classes and 8 evenly spaced indices
            num_classes = len(unique_classes)
            tick_indices = np.linspace(0, num_classes - 1, 2, dtype=int)
            tick_labels = unique_classes[tick_indices]

            # Shift tick positions to center of cells by adding 0.5
            centered_ticks = tick_indices + 0.5

            # Set ticks at center
            plt.xticks(ticks=centered_ticks, labels=tick_labels, fontsize=10)
            plt.yticks(ticks=centered_ticks, labels=tick_labels, fontsize=10)

            plt.gca().invert_yaxis()

            # Increase colorbar tick label size
            heatmap.collections[0].colorbar.ax.tick_params(labelsize=10)  # Adjust size as needed

            plt.show()

