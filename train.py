import os
import time
from datetime import datetime
import argparse
import numpy as np
import random
import visdom
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import utils.compute_utils as utils
from latent_filter import LatentFilter
from utils.datasets import SoftObjects
from utils.plot_latent import validate_lf

# Seeding for reproducibility
np.random.seed(0)
torch.manual_seed(0)
random.seed(0)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', '1', 'yes', 'y'):
        return True
    elif v.lower() in ('false', '0', 'no', 'n'):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def compute_elbo(latent_filter, fsr, acc, action, label, hyperparam):
    """
    Computes the ELBO for the latent filter
    :param lf: tactile latent filter model
    :param obs: tactile observation
    :param action: actions
    :param labels: gt labels
    :param H: % Horizon to feed, rest mask and blind prediction, improves dynamics learning
    :return:
    ELBO Loss
    """
    batch_size, T, _ = action.shape

    (prior_params_y_f, y_params_f, ys_f, prior_params_z_f, z_params_f, zs_f,
    fsrs_hat_f, fsr_hat_params_f, fsr_f, accs_hat_f, acc_hat_params_f, acc_f,
    hs_f, cs_f) = latent_filter.filter(fsr, acc, action, label)

    prior_params_y = torch.stack(prior_params_y_f, dim=1).view(batch_size, (T - 1), latent_filter.dim_y, 2)
    y_params = torch.stack(y_params_f, dim=1).view(batch_size, (T - 1), latent_filter.dim_y, 2)
    ys = torch.stack(ys_f, dim=1).view(batch_size, (T - 1), latent_filter.dim_y)
    prior_params_z = torch.stack(prior_params_z_f, dim=1).view(batch_size, T, latent_filter.dim_z, 2)
    z_params = torch.stack(z_params_f, dim=1).view(batch_size, T, latent_filter.dim_z, 2)
    zs = torch.stack(zs_f, dim=1).view(batch_size, T, latent_filter.dim_z)

    if latent_filter.vae.onlyacc or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
        acc_recon = torch.stack(accs_hat_f, dim=1)
        acc_recon_params = torch.stack(acc_hat_params_f, dim=1)
        acc_t_1 = torch.stack(acc_f, dim=1)
        log_accpx = latent_filter.vae.acc_dist.log_density_pro(acc_t_1, params=acc_recon_params).view(batch_size, -1).sum(1)
    if latent_filter.vae.onlyfsr or latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
        mask_values = [1.0 if latent_filter.vae.first_layer else 0.0,
                       1.0 if latent_filter.vae.second_layer else 0.0]

        fsr_recon = torch.stack(fsrs_hat_f, dim=1)
        fsr_recon_params = torch.stack(fsr_hat_params_f, dim=1)
        fsr_t_1 = torch.stack(fsr_f, dim=1)
        # Create a mask with shape [1, 1, 1, 2] to broadcast over batch, height, and width.
        mask = torch.tensor(mask_values, device=fsr_t_1.device).view(1, 1, 1, 2)
        # Multiply fsr by the mask
        fsr_t_1 = fsr_t_1 * mask
        log_fsrpx = latent_filter.vae.fsr_dist.log_density_pro(fsr_t_1, params=fsr_recon_params).view(batch_size, -1).sum(1)

    if latent_filter.vae.earlyfusion or latent_filter.vae.latefusion:
        loglike = torch.mean(log_fsrpx) + torch.mean(log_accpx)
    elif latent_filter.vae.onlyfsr:
        loglike = torch.mean(log_fsrpx)
    else:
        loglike = torch.mean(log_accpx)

    logpz = latent_filter.vae.prior_dist.log_density(zs, params=prior_params_z).view(batch_size, -1).sum(1)
    logqz_condx = latent_filter.vae.q_dist.log_density(zs, params=z_params).view(batch_size, -1).sum(1)

    logpy = latent_filter.prior_dist_y.log_density(ys, params=prior_params_y).view(batch_size, -1).sum(1)
    logqy_condx = latent_filter.q_dist_y.log_density(ys, params=y_params).view(batch_size, -1).sum(1)

    elbo = loglike*0.075 + hyperparam['lamb']*(torch.mean(logpz - logqz_condx)) + hyperparam['beta']*torch.mean(logpy - logqy_condx)
    elbo *= 0.5
    return elbo, elbo.detach()

def anneal_kl(hyperparam, num_iterations, iteration):
    """
    Annealing function for the hyperparameters
    :param hyperparam: dict of the hyperparameters
    :param num_iterations: total number of iteration of training
    :param iteration: current iteration
    :return:
    """
    # Annealing function for the gamma, beta and lamda terms
    decay_rate_lamb = np.log(hyperparam['lamb_end'] / hyperparam['lamb_start']) / num_iterations
    hyperparam['lamb'] = hyperparam['lamb_start'] * np.exp(decay_rate_lamb * iteration)

    decay_rate_beta = np.log(hyperparam['beta_end'] / hyperparam['beta_start']) / num_iterations
    hyperparam['beta'] = hyperparam['beta_start'] * np.exp(decay_rate_beta * iteration)

def main():
    # parse command line arguments
    parser = argparse.ArgumentParser(description="parse args")
    parser.add_argument('--num_objects', default=32, type=int, help='Number of objects')
    parser.add_argument('-dist', default='normal', type=str, choices=['normal', 'laplace', 'flow'])
    parser.add_argument('-n', '--num-epochs', default=1000, type=int, help='number of training epochs')
    parser.add_argument('-b', '--batch-size', default=64, type=int, help='batch size')
    parser.add_argument('--learning-rate', default=1e-5, type=float, help='learning rate')
    parser.add_argument('--dim_z', default=16, type=int, help='size of latent dimension z')
    parser.add_argument('--dim_y', default=16, type=int, help='size of latent dimension y')
    parser.add_argument('--dim_h', default=32, type=int, help='size of hidden layer dimension of LSTM')
    parser.add_argument('--lambs', default=2e4, type=float, help='KL Regularization factor start')
    parser.add_argument('--lambe', default=5e4, type=float, help='KL Regularization factor end')
    parser.add_argument('--betas', default=0.05, type=float, help='KL Regularization factor start')
    parser.add_argument('--betae', default=2, type=float, help='KL Regularization factor end')
    parser.add_argument('--fsr_std', default=0.25, type=float, help='Standard Deviation of fsr distribution ')
    parser.add_argument('--acc_std', default=0.035, type=float, help='Standard Deviation of acc distribution')
    parser.add_argument('--stdy', default=0.01, type=float, help='Standard Deviation of y space')
    parser.add_argument('--onlyacc', default=False, type=str2bool, help='Use only acc')
    parser.add_argument('--onlyfsr', default=False, type=str2bool, help='Use only fsr')
    parser.add_argument('--earlyfusion', default=False, type=str2bool, help='Use early fusion based acc and fsr')
    parser.add_argument('--latefusion', default=True, type=str2bool, help='Use late fusion based acc and fsr')
    parser.add_argument('--first_layer', default=1, type=int, help='Use the first layer fsr value')
    parser.add_argument('--second_layer', default=1, type=int, help='Use the second layer fsr value')
    parser.add_argument('--skin_type', default='ecoflex-00-31', help='Select skin type to train on')
    parser.add_argument('--interaction_type', default='precession', help='Select interaction type to train on - pressing, precision, slipping')
    parser.add_argument('--lambda-anneal', default=True, type=bool, help='Use annealing of lambda hyperparameter or Constrained optimisation')
    parser.add_argument('--beta-anneal', default=True, type=bool, help='Use annealing of beta hyperparameter or Constrained optimisation')
    parser.add_argument('--use_cuda', default=True, type=bool, help='Use cuda or not, set False for CPU testing')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--validate', default=True, type=bool, help='Perform validation or not')
    parser.add_argument('--visdom', default=True, type=bool, help='Use Visdom for real time plotting, makes it slower')
    parser.add_argument('--showplots', default=True, type=bool,  help='Use Visdom for real time plotting, makes it slower')
    parser.add_argument('--saveplots', default=False, type=bool, help='Alternative to visdom for saving the plots, makes it slower')
    parser.add_argument('--save', default='results_eval/', help='Path to save the models')
    parser.add_argument('--debug_dir', default='dump/training/', help='Path to save the dump files')
    parser.add_argument('--log_freq', default=200, type=int, help='num iterations per log')

    args = parser.parse_args()

    if args.use_cuda:
        torch.cuda.set_device(args.gpu)
        args.cuda = True

    # Data Loader
    print('Loading Dataset')
    train_dataset_params = [args.skin_type, args.interaction_type, 'training']
    train_dataset = SoftObjects(train_dataset_params)
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size, shuffle=True)

    if args.validate:
        val_dataset_params = [args.skin_type, args.interaction_type, 'validation']
        val_dataset = SoftObjects(val_dataset_params)
        val_loader = DataLoader(dataset=val_dataset, batch_size=args.batch_size, shuffle=False)

    print('Done')

    latent_filter = LatentFilter(args)

    # Create folders for the saving the model
    now = datetime.now()
    date_time = now.strftime("%m_%d_%H_%M")
    out_dir = os.path.join(args.save, args.skin_type, args.interaction_type, date_time)
    debug_dir = os.path.join(args.debug_dir, args.skin_type, args.interaction_type, date_time)

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    if not os.path.exists(debug_dir):
        os.makedirs(debug_dir)
    
    # Save the args in the results directory
    args_dict = vars(args)  # Convert Namespace to dict
    with open(out_dir + '/args.txt', 'w') as file:
        for key, value in args_dict.items():
            file.write(f"{key}: {value}\n")

    # setup the optimizer
    optimizer = optim.Adam(latent_filter.parameters(), lr=args.learning_rate)

    # setup hyperparameter dict
    hyperparam = {'lamb': args.lambs, 'lamb_start': args.lambs, 'lamb_end': args.lambe, 'beta': args.betas, 'beta_start': args.betas, 'beta_end': args.betae}

    # setup visdom for visualization
    if args.visdom:
        vis = visdom.Visdom(port=8097)

    train_elbo = []

    # training loop
    num_iterations = len(train_loader) * args.num_epochs
    iteration = 0
    elbo_running_mean = utils.RunningAverageMeter()
    print('Total iteration of training: ', num_iterations)
    while iteration < num_iterations:
        for i, values in enumerate(train_loader):
            fsr, acc, _, action, label = values
            batch_time = time.time()
            latent_filter.train()
            optimizer.zero_grad()

            # transfer to GPU and ensure float32 type
            fsr = fsr.cuda().to(dtype=torch.float32)
            acc = acc.cuda().to(dtype=torch.float32)
            action = action.cuda().to(dtype=torch.float32)
            label = label.cuda().to(dtype=torch.float32)

            # do ELBO gradient and accumulate loss
            obj, elbo = compute_elbo(latent_filter, fsr, acc, action, label, hyperparam)

            if utils.isnan(obj).any():
                raise ValueError('NaN spotted in objective.')

            obj.mul(-1).backward()
            elbo_running_mean.update(elbo.mean().item())
            optimizer.step()
            if args.lambda_anneal:
                anneal_kl(hyperparam, num_iterations, iteration)

            # report training diagnostics
            if iteration % args.log_freq == 0:
                train_elbo.append(elbo_running_mean.avg)
                print(
                    '[iteration %03d] time: %.2f \tlambda %.2f \tbeta %.5f training ELBO: %.4f (%.4f)' % (
                        iteration, time.time() - batch_time, hyperparam['lamb'], hyperparam['beta'],
                        elbo_running_mean.val, elbo_running_mean.avg))

                utils.save_checkpoint({
                    'state_dict': latent_filter.state_dict(),
                    'args': args}, out_dir, iteration)

                if args.validate:
                    latent_filter.eval()
                    validate_lf(val_loader, latent_filter, out_dir, iteration, save_plot=args.saveplots, show_plot=args.showplots, vis=vis)
            iteration += 1


if __name__ == '__main__':
    trainer = main()
