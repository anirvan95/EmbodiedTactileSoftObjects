import os
import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from scipy.spatial.distance import pdist, squareform
import torch
import random
import numpy as np
import imageio
import umap

layout_def = {
    'scene': {
        'xaxis': {'range': [-0.1, 0.1]},
        'yaxis': {'range': [-0.1, 0.1]},
        'zaxis': {'range': [0, 0.1]},
    }
}

# Seeding for reproducibility
np.random.seed(0)
torch.manual_seed(0)
random.seed(0)

# Dataset specific parameters
fsr_obs_dim = [28, 28, 2]
acc_obs_dim = [28, 28, 1]
action_dim = 6
horizon = 75

win_acc_test_reco = None
win_fsr_test_reco = None
win_space_y = None
win_space_z = None
win_label = None

def compute_distances(features, labels):
    unique_classes = np.unique(labels)

    # Initialize the distance matrix
    distance_matrix = np.zeros((len(unique_classes), len(unique_classes)))

    # Compute intra-class distances
    for i, cls in enumerate(unique_classes):
        class_indices = np.where(labels == cls)[0]
        class_features = features[class_indices]

        if len(class_features) > 1:  # Ensure there are at least 2 samples
            distances = pdist(class_features)  # Pairwise distances
            intra_class_distance = np.mean(distances)  # Average intra-class distance
            distance_matrix[i, i] = intra_class_distance

    # Compute inter-class distances
    for i in range(len(unique_classes)):
        for j in range(i + 1, len(unique_classes)):
            class_i_features = features[labels == unique_classes[i]]
            class_j_features = features[labels == unique_classes[j]]

            # Compute pairwise distances between the two classes
            distances = pdist(np.vstack([class_i_features, class_j_features]))
            inter_class_distance = np.mean(distances)  # Average inter-class distance
            distance_matrix[i, j] = inter_class_distance
            distance_matrix[j, i] = inter_class_distance  # Symmetric matrix

    return distance_matrix, unique_classes


def validate_lf(test_loader, latent_filter, out_dir, iteration, save_plot=False, show_plot=False, vis=None):
    first = True
    with (torch.no_grad()):
        for i, values in enumerate(test_loader):
            fsr, acc, _, action, label = values

            # transfer to GPU and ensure float32 type
            fsr = fsr.cuda().to(dtype=torch.float32)
            acc = acc.cuda().to(dtype=torch.float32)
            action = action.cuda().to(dtype=torch.float32)
            label = label.cuda().to(dtype=torch.float32)

            (prior_params_y_f, y_params_f, ys_f, prior_params_z_f, z_params_f, zs_f,
             fsrs_hat_f, fsr_hat_params_f, fsr_f, accs_hat_f, acc_hat_params_f, acc_f,
             hs_f, cs_f) = latent_filter.filter(fsr, acc, action, label)

            # Move results to CPU to reduce GPU memory usage
            y_params_f = torch.stack(y_params_f, dim=1).cpu()
            z_params_f = torch.stack(z_params_f, dim=1).cpu()
            if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                acc_recon_f = torch.stack(accs_hat_f, dim=1).cpu()
                acc_gt_f = torch.stack(acc_f, dim=1).cpu()
            if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                mask_values = [1.0 if latent_filter.vae.first_layer else 0.0,
                               1.0 if latent_filter.vae.second_layer else 0.0]

                fsr_t_1 = torch.stack(fsr_f, dim=1)
                # Create a mask with shape [1, 1, 1, 2] to broadcast over batch, height, and width.
                mask = torch.tensor(mask_values, device=fsr_t_1.device).view(1, 1, 1, 2)
                # Multiply fsr by the mask
                fsr_t_1 = fsr_t_1 * mask
                fsr_recon_f = torch.stack(fsrs_hat_f, dim=1).cpu()
                fsr_gt_f = fsr_t_1.cpu()

            if first:
                y_params, z_params = y_params_f, z_params_f
                if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    acc_recons = acc_recon_f
                    acc_gts = acc_gt_f
                if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    fsr_recons = fsr_recon_f
                    fsr_gts = fsr_gt_f
                labels_test = label[:, :, 0:1].cpu()
                first = False
            else:
                y_params = torch.cat((y_params, y_params_f), dim=0)
                z_params = torch.cat((z_params, z_params_f), dim=0)
                if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    acc_recons = torch.cat((acc_recons, acc_recon_f), dim=0)
                    acc_gts = torch.cat((acc_gts, acc_gt_f), dim=0)
                if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    fsr_recons = torch.cat((fsr_recons, fsr_recon_f), dim=0)
                    fsr_gts = torch.cat((fsr_gts, fsr_gt_f), dim=0)
                labels_test = torch.cat((labels_test, label[:, :, 0:1].cpu()), dim=0)

    num_test_samples = labels_test.shape[0]
    object_ind = labels_test.reshape(-1)
    cmap1 = plt.get_cmap('tab20b')
    color_vals =  cmap1(object_ind.numpy() / 32)
    color_vals = color_vals[:, 0:3]
    color_vals = color_vals.reshape(num_test_samples, horizon, 3)

    # if show_plot:
    #       global win_label
    #       label_scatter = labels_test.reshape(-1).numpy()
    #       label_ind = np.arange(num_test_samples*horizon)
    #       label_scatter = np.concatenate((label_ind[:, None], label_scatter[:, None]), axis=-1)
    #       color_scatter = color_vals.reshape(num_test_samples*horizon, 3)
    #       color_scatter = color_scatter * 255
    #       color_scatter = color_scatter.astype(int)
    #       win_label = vis.scatter(label_scatter, opts={'caption': 'labels', 'markercolor': color_scatter, 'markersize': 10}, win=win_label)

    # ############################################### Plot reconstruction #############################################
    if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
        acc_recon_mean = torch.mean(acc_recons, dim=(2, 3, 4))
        acc_gt_mean = torch.mean(acc_gts, dim=(2, 3, 4))
        fig, ax = plt.subplots(3, 3, figsize=(5, 5))
        index = 0
        for i in range(3):
            for j in range(3):
                ax[i, j].plot(acc_recon_mean[index, :].detach().numpy(), '.r')
                ax[i, j].plot(acc_gt_mean[index, :].detach(), '.b')
                index += int(num_test_samples / 9)  # 9 the samples

        if show_plot:
            global win_acc_test_reco
            win_acc_test_reco = vis.matplot(plt, win=win_acc_test_reco)
            plt.close()
        elif save_plot:
            recon_fig_name = os.path.join(out_dir, 'acc_reconstructed_' + str(iteration) + '.png')
            plt.savefig(recon_fig_name)
            plt.close()

    if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
        fsr_recon_mean = torch.mean(fsr_recons, dim=(2, 3, 4))
        fsr_gt_mean = torch.mean(fsr_gts, dim=(2, 3, 4))
        fig, ax = plt.subplots(3, 3, figsize=(5, 5))
        index = 0
        for i in range(3):
            for j in range(3):
                ax[i, j].plot(fsr_recon_mean[index, :].detach().numpy(), '.m')
                ax[i, j].plot(fsr_gt_mean[index, :].detach(), '.c')
                index += int(num_test_samples / 9)  # 9 the samples

        if show_plot:
            global win_fsr_test_reco
            win_fsr_test_reco = vis.matplot(plt, win=win_fsr_test_reco)
            plt.close()
        elif save_plot:
            recon_fig_name = os.path.join(out_dir, 'fsr_reconstructed_' + str(iteration) + '.png')
            plt.savefig(recon_fig_name)
            plt.close()


    # ############################################### Plot Y-Latent Space #############################################
    color_vals_y = color_vals[:, 0:-1, :]
    color_vals_y = color_vals_y.reshape(num_test_samples * (horizon - 1), 3)
    color_vals_y_visdom = color_vals_y*255
    color_vals_y_visdom = color_vals_y_visdom.astype(int)
    qy_means = y_params[:, :, :, 0]
    qy_means = qy_means.reshape(num_test_samples * (horizon - 1), latent_filter.dim_y)
    var_y = torch.std(qy_means.contiguous(), dim=0).pow(2)
    var_sort, dim_y = torch.sort(var_y)
    qy_means_inf = qy_means[:, dim_y[-3:]]
    if show_plot:
        global win_space_y
        win_space_y = vis.scatter(qy_means_inf,
                                  opts={'caption': 'latent vis y space', 'markercolor': color_vals_y_visdom, 'markersize': 2.5,
                                        'layout': layout_def},
                                  win=win_space_y)
    elif save_plot:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(qy_means_inf[:, 0], qy_means_inf[:, 1], qy_means_inf[:, 2], c=color_vals_y, s=10)
        plt.savefig(os.path.join(out_dir, 'latent_y_space_'+str(iteration)+'.png'))
        plt.close()

    # ############################################### Plot Z-Latent Space #############################################
    color_vals_z = color_vals.reshape(num_test_samples*horizon, 3)
    color_vals_z_visdom = color_vals_z*255
    color_vals_z_visdom = color_vals_z_visdom.astype(int)
    qz_means = z_params[:, :, :, 0]
    qz_means = qz_means.reshape(num_test_samples * horizon, latent_filter.dim_z)
    var_z = torch.std(qz_means.contiguous(), dim=0).pow(2)
    var_sort, dim_z = torch.sort(var_z)
    qz_means_inf = qz_means[:, dim_z[-3:]]
    if show_plot:
         global win_space_z
         win_space_z = vis.scatter(qz_means_inf,
                                       opts={'caption': 'latent vis z space', 'markercolor': color_vals_z_visdom,
                                             'markersize': 2.5,
                                             'layout': layout_def},
                                       win=win_space_z)
    elif save_plot:
         fig = plt.figure(figsize=(10, 8))
         ax = fig.add_subplot(111, projection='3d')
         ax.scatter(qz_means_inf[:, 0], qz_means_inf[:, 1], qz_means_inf[:, 2], c=color_vals_z, s=10)
         plt.savefig(os.path.join(out_dir, 'latent_z_space_' + str(iteration) + '.png'))
         plt.close()



def format(x):
    img = torch.clip(x * 255., 0, 255).to(torch.uint8)
    return img.view(-1, 32, 32).numpy()


def display_video(x, x_recon, filename):
    # TODO: Fix display video for presentation
    T = 14
    frames = []
    for i in range(T):
        gt = format(x[i])
        pred = format(x_recon[i])
        img = np.concatenate([gt, pred], axis=1).squeeze()
        # cv2.imshow(mat=img, winname='generated')
        # cv2.waitKey(5)
        # plt.imshow(img)
        # plt.show()
        frames.append(img)

    with imageio.get_writer(f"{filename}.mp4", mode="I") as writer:
        for idx, frame in enumerate(frames):
            writer.append_data(frame)