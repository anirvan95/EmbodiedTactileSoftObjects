# Generates the output.npz for a particular checkpoint and iterations
import os
import argparse
import numpy as np
import random
import torch
from torch.utils.data import DataLoader
from latent_filter import LatentFilter
from utils.datasets import SoftObjects
import matplotlib

# Seeding for reproducibility
np.random.seed(0)
torch.manual_seed(0)
random.seed(0)


def apply_colormap(image, cmap='viridis'):
    colormap = matplotlib.colormaps[cmap]  # Get the colormap
    colored_image = colormap(image)[:, :, :3]*255  # Apply colormap and drop alpha channel
    colored_image = np.clip(colored_image, 0, 255).astype(np.uint8)
    return colored_image


def parse_value(value):
    if isinstance(value, bool):  # Handle direct boolean input
        return value
    if isinstance(value, (int, float)):  # Return numbers as-is
        return value
    value_lower = value.lower()

    # Boolean conversion
    if value_lower in ('true', '1', 'yes', 'y'):
        return True
    elif value_lower in ('false', '0', 'no', 'n'):
        return False

    # Numeric conversion
    try:
        if "." in value or "e" in value_lower:  # Handle floats including scientific notation
            return float(value)
        return int(value)  # Convert to int if possible
    except ValueError:
        return value  # Return as string if conversion fails


def load_args_from_file(file_path):
    args = argparse.Namespace()
    with open(file_path, "r") as f:
        for line in f:
            key, value = line.strip().split(": ", 1)
            setattr(args, key, parse_value(value))

    return args


def main():
    model_path = os.path.join('results', 'ecoflex-00-31', 'precession', 'fsr_tb') # change here for different modalities [acc, fsr_b, fsr_t, fsr_tb, multi_e, multi_l]
    args = load_args_from_file(os.path.join(model_path, 'args.txt'))

    # Data Loader
    print('Loading Dataset')

    test_dataset_params = [args.skin_type, args.interaction_type, 'testing']
    test_dataset = SoftObjects(test_dataset_params)
    test_loader = DataLoader(dataset=test_dataset, batch_size=48, shuffle=False)

    latent_filter = LatentFilter(args)

    # Load the trained model
    checkpoints_path = os.path.join(model_path, 'latent_model.pth')
    checkpt = torch.load(checkpoints_path, weights_only=False)
    state_dict = checkpt['state_dict']
    latent_filter.load_state_dict(state_dict)
    print('Latent model loaded successfully')

    latent_filter.eval()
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
            '''
            # Saving reconstruction overloads memory !! 
            if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                acc_recon_f = torch.stack(accs_hat_f, dim=1).cpu()
                acc_gt_f = torch.stack(acc_f, dim=1).cpu()
            if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                mask_values = [1.0 if latent_filter.vae.first_layer else 0.0,
                               1.0 if latent_filter.vae.first_layer else 0.0]

                fsr_t_1 = torch.stack(fsr_f, dim=1)
                # Create a mask with shape [1, 1, 1, 2] to broadcast over batch, height, and width.
                mask = torch.tensor(mask_values, device=fsr_t_1.device).view(1, 1, 1, 2)
                # Multiply fsr by the mask
                fsr_t_1 = fsr_t_1 * mask
                fsr_recon_f = torch.stack(fsrs_hat_f, dim=1).cpu()
                fsr_gt_f = fsr_t_1.cpu()
            '''
            if first:
                y_params, z_params = y_params_f, z_params_f
                '''
                if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    acc_recons = acc_recon_f
                    acc_gts = acc_gt_f
                if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    fsr_recons = fsr_recon_f
                    fsr_gts = fsr_gt_f
                '''
                labels_test = label.cpu()
                first = False
            else:
                y_params = torch.cat((y_params, y_params_f), dim=0)
                z_params = torch.cat((z_params, z_params_f), dim=0)
                '''
                if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    acc_recons = torch.cat((acc_recons, acc_recon_f), dim=0)
                    acc_gts = torch.cat((acc_gts, acc_gt_f), dim=0)
                if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
                    fsr_recons = torch.cat((fsr_recons, fsr_recon_f), dim=0)
                    fsr_gts = torch.cat((fsr_gts, fsr_gt_f), dim=0)
                '''
                labels_test = torch.cat((labels_test, label.cpu()), dim=0)

    # Save the variables.
    y_params = y_params.numpy()
    z_params = z_params.numpy()
    labels_test = labels_test.numpy()

    # Construct the output path
    np.savez(os.path.join(model_path, 'output.npz'),
             y_params=y_params,
             z_params=z_params,
             labels_test=labels_test)


if __name__ == '__main__':
    tester = main()