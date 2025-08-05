# Define different combination of deep networks to test the multi-modality in seamless way
import numpy as np
import random

import torch
import torch.nn as nn
from torch.autograd import Variable
import utils.dist as dist

# Seeding for reproducibility
np.random.seed(0)
torch.manual_seed(0)
random.seed(0)

# Dataset specific parameters
fsr_obs_dim = [28, 28, 2]
acc_obs_dim = [28, 28, 1]
action_dim = 6
horizon = 75

##################################################### Unimodal FSR ############################################
class FSREncoder(nn.Module):
    """
    CNN+FC FSR Encoder
    """
    def __init__(self, latent_dim, cnn_out_dim, device, first_layer=1, second_layer=1):
        super(FSREncoder, self).__init__()
        self.latent_dim = latent_dim
        self.cnn_out_dim = cnn_out_dim
        self.first_layer = first_layer # whether to use first layer or mask it
        self.second_layer = second_layer  # whether to use second layer or mask it

        # Ensure at least one of the layers is nonzero
        assert first_layer != 0 or second_layer != 0

        self.fsr_cnn = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )

        self.fc = nn.Linear(self.cnn_out_dim, self.latent_dim)

        self.device = device

    def forward(self, fsr, acc):
        batch_size = fsr.shape[0]
        mask_values = [1.0 if self.first_layer else 0.0,
                       1.0 if self.second_layer else 0.0]
        # Create a mask with shape [1, 1, 1, 2] to broadcast over batch, height, and width.
        mask = torch.tensor(mask_values, device=fsr.device).view(1, 1, 1, 2)
        # Multiply fsr by the mask
        fsr = fsr * mask

        fsr = fsr.permute(0, 3, 1, 2)
        z = self.fc(self.fsr_cnn(fsr).reshape(batch_size, -1))
        return z


class FSRDecoder(nn.Module):
    """
    FC+DCNN FSR decoder
    """
    def __init__(self, latent_dim, cnn_out_dim, fsr_std, device):
        super(FSRDecoder, self).__init__()
        self.device = device
        self.std = fsr_std
        self.cnn_out_dim = cnn_out_dim

        self.fc = nn.Linear(latent_dim, self.cnn_out_dim)

        self.fsr_deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 2, kernel_size=3, stride=1, padding=1),
        )


    def forward(self, z):
        fc_out = self.fc(z)
        fc_out = fc_out.reshape(-1, 128, 7, 7)  # Shape for FSR
        fsr_reconstructed = self.fsr_deconv(fc_out)
        # Permute back to original shape
        fsr_reconstructed = fsr_reconstructed.permute(0, 2, 3, 1)

        mu_fsr = fsr_reconstructed
        sigma_fsr = Variable(torch.ones(z.size(0), fsr_obs_dim[0], fsr_obs_dim[1], fsr_obs_dim[2])*np.log(self.std))
        sigma_fsr = sigma_fsr.to(self.device)
        fsr_params = torch.concat([mu_fsr[:, :, :, :, None], sigma_fsr[:, :, :, :, None]], dim=-1)

        return fsr_params, None

##################################################### Unimodal Acceleration ############################################
class ACCEncoder(nn.Module):
    """
    CNN+FC ACC Encoder
    """

    def __init__(self, latent_dim, cnn_out_dim, device):
        super(ACCEncoder, self).__init__()
        self.latent_dim = latent_dim
        self.cnn_out_dim = cnn_out_dim

        self.acc_cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        self.fc = nn.Linear(self.cnn_out_dim,  self.latent_dim)
        self.device = device

    def forward(self, fsr, acc):
        batch_size = acc.shape[0]
        acc = acc.permute(0, 3, 1, 2)
        z = self.fc(self.acc_cnn(acc).reshape(batch_size, -1))
        return z

class ACCDecoder(nn.Module):
    """
    FC+DCNN ACC decoder
    """
    def __init__(self, latent_dim, cnn_out_dim, acc_std, device):
        super(ACCDecoder, self).__init__()
        self.device = device
        self.std = acc_std
        self.cnn_out_dim = cnn_out_dim

        self.fc = nn.Linear(latent_dim,  self.cnn_out_dim)

        self.acc_deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, z):
        batch_size = z.shape[0]
        fc_out = self.fc(z)
        fc_out = fc_out.reshape(-1, 128, 7, 7)
        acc_reconstructed = self.acc_deconv(fc_out)
        # Permute back to original shape
        acc_reconstructed = acc_reconstructed.permute(0, 2, 3, 1)

        mu_acc = acc_reconstructed
        sigma_acc = Variable(torch.ones(z.size(0), acc_obs_dim[0], acc_obs_dim[1], acc_obs_dim[2])*np.log(self.std))
        sigma_acc = sigma_acc.to(self.device)
        acc_params = torch.concat([mu_acc[:, :, :, :, None], sigma_acc[:, :, :, :, None]], dim=-1)

        return None, acc_params

##################################################### Multimodal FSR+ACC ############################################

class TactileEFEncoder(nn.Module):
    """
    CNN+FC FSR+ACC Encoder with early fusion approach i.e. acc is added as another channel
    """
    def __init__(self, latent_dim, cnn_out_dim, device, first_layer=1, second_layer=1):
        super(TactileEFEncoder, self).__init__()
        self.latent_dim = latent_dim
        self.cnn_out_dim = cnn_out_dim
        self.first_layer = first_layer
        self.second_layer = second_layer

        # Ensure at least one of the layers is nonzero
        assert first_layer != 0 or second_layer != 0

        self.tactile_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

        self.fc = nn.Linear(self.cnn_out_dim,  self.latent_dim)  # Output latent dimension
        self.device = device

    def forward(self, fsr, acc):
        batch_size = fsr.shape[0]
        mask_values = [1.0 if self.first_layer else 0.0,
                       1.0 if self.second_layer else 0.0]
        # Create a mask with shape [1, 1, 1, 2] to broadcast over batch, height, and width.
        mask = torch.tensor(mask_values, device=fsr.device).view(1, 1, 1, 2)
        # Multiply fsr by the mask
        fsr = fsr * mask
        tactile_obs = torch.cat((fsr, acc), dim=-1)
        tactile_obs = tactile_obs.permute(0, 3, 1, 2)
        z = self.fc(self.tactile_cnn(tactile_obs).reshape(batch_size, -1))
        return z

class TactileEFDecoder(nn.Module):
    """
    FC+DCNN FSR+ACC Decoder with early fusion approach i.e. acc is added as another channel
    """
    def __init__(self, latent_dim, cnn_out_dim, fsr_std, acc_std, device):
        super(TactileEFDecoder, self).__init__()
        self.device = device
        self.fsr_std = fsr_std
        self.acc_std = acc_std
        self.cnn_out_dim = cnn_out_dim

        self.fc = nn.Linear(latent_dim,  self.cnn_out_dim)

        # Transposed CNN layers to upsample back to (48, 48, 3)
        self.tactile_deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, z):
        fc_out = self.fc(z)
        fc_out = fc_out.reshape(-1, 128, 7, 7)
        tactile_reconstructed = self.tactile_deconv(fc_out)
        # Permute back to original shape
        tactile_reconstructed = tactile_reconstructed.permute(0, 2, 3, 1)

        mu_fsr = tactile_reconstructed[:, :, :, 0:2]
        mu_acc = tactile_reconstructed[:, :, :, 2:]

        sigma_fsr = Variable(torch.ones(z.size(0), fsr_obs_dim[0], fsr_obs_dim[1], fsr_obs_dim[2]) * np.log(self.fsr_std))
        sigma_fsr = sigma_fsr.to(self.device)

        fsr_params = torch.concat([mu_fsr[:, :, :, :, None], sigma_fsr[:, :, :, :, None]], dim=-1)

        sigma_acc = Variable(torch.ones(z.size(0), acc_obs_dim[0], acc_obs_dim[1], acc_obs_dim[2]) * np.log(self.acc_std))
        sigma_acc = sigma_acc.to(self.device)

        acc_params = torch.concat([mu_acc[:, :, :, :, None], sigma_acc[:, :, :, :, None]], dim=-1)

        return fsr_params, acc_params

class TactileLFEncoder(nn.Module):
    """
    CNN+FC FSR+ACC Encoder with late fusion approach - accel and fsr are processed separately and then fused)
    """
    def __init__(self, latent_dim, fuse_out_dim, device, first_layer=1, second_layer=1):
        super(TactileLFEncoder, self).__init__()
        self.latent_dim = latent_dim
        self.fuse_out_dim = fuse_out_dim
        self.first_layer = first_layer
        self.second_layer = second_layer
        assert first_layer != 0 or second_layer != 0 # Here we can also check for combination of

        self.first_layer = first_layer  # whether to use first layer or mask it
        self.second_layer = second_layer  # whether to use second layer or mask it

        # Ensure at least one of the layers is nonzero
        assert first_layer != 0 or second_layer != 0

        self.fsr_cnn = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.acc_cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )
        self.fc = nn.Sequential(
            nn.Linear(self.fuse_out_dim, self.latent_dim)  # Output latent dimension
        )
        self.device = device

    def forward(self, fsr, acc):
        batch_size = fsr.shape[0]
        mask_values = [1.0 if self.first_layer else 0.0,
                       1.0 if self.second_layer else 0.0]
        # Create a mask with shape [1, 1, 1, 2] to broadcast over batch, height, and width.
        mask = torch.tensor(mask_values, device=fsr.device).view(1, 1, 1, 2)
        # Multiply fsr by the mask
        fsr = fsr * mask

        fsr = fsr.permute(0, 3, 1, 2)
        fsr_h = self.fsr_cnn(fsr).reshape(batch_size, -1)
        acc = acc.permute(0, 3, 1, 2)
        acc_h = self.acc_cnn(acc).reshape(batch_size, -1)

        z = self.fc(torch.cat((fsr_h, acc_h), dim=-1))

        return z


class TactileLFDecoder(nn.Module):
    """
    FC+DCNN ACC decoder
    """
    def __init__(self, latent_dim, fuse_out_dim, fsr_std, acc_std, device):
        super(TactileLFDecoder, self).__init__()
        self.device = device
        self.fsr_std = fsr_std
        self.acc_std = acc_std
        self.fuse_out_dim = fuse_out_dim

        self.fc = nn.Sequential(
            nn.Linear(latent_dim,  self.fuse_out_dim),
        )
        self.fsr_deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 2, kernel_size=3, stride=1, padding=1),
        )
        self.acc_deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=1, padding=1),
        )


    def forward(self, z):
        batch_size = z.shape[0]
        tac_out = self.fc(z)
        fsr_out = tac_out[:, :128*7*7]
        acc_out = tac_out[:, 128*7*7:]

        fsr_out = fsr_out.reshape(-1, 128, 7, 7)
        fsr_reconstructed = self.fsr_deconv(fsr_out)
        # Permute back to original shape
        fsr_reconstructed = fsr_reconstructed.permute(0, 2, 3, 1)

        mu_fsr = fsr_reconstructed
        sigma_fsr = Variable(torch.ones(z.size(0), fsr_obs_dim[0], fsr_obs_dim[1], fsr_obs_dim[2])*np.log(self.fsr_std))
        sigma_fsr = sigma_fsr.to(self.device)
        fsr_params = torch.concat([mu_fsr[:, :, :, :, None], sigma_fsr[:, :, :, :, None]], dim=-1)

        acc_out = acc_out.reshape(-1, 128, 7, 7)
        acc_reconstructed = self.acc_deconv(acc_out)
        # Permute back to original shape
        acc_reconstructed = acc_reconstructed.permute(0, 2, 3, 1)

        mu_acc = acc_reconstructed
        sigma_acc = Variable(torch.ones(z.size(0), acc_obs_dim[0], acc_obs_dim[1], acc_obs_dim[2]) * np.log(self.acc_std))
        sigma_acc = sigma_acc.to(self.device)
        acc_params = torch.concat([mu_acc[:, :, :, :, None], sigma_acc[:, :, :, :, None]], dim=-1)

        return fsr_params, acc_params

##################################################### Z-Space VAE #####################################################
class VAE(nn.Module):
    def __init__(self, dim_z, fsr_std=0.75, acc_std=0.75, onlyacc=False, onlyfsr = False, earlyfusion=True, latefusion=False, first_layer=1, second_layer=1, use_cuda=True):
        super(VAE, self).__init__()

        try:
            active_choices = sum([onlyacc, onlyfsr, earlyfusion, latefusion])
            assert active_choices == 1
        except AssertionError:
            print(
                "Error: Invalid argument combination. Please ensure exactly one of 'onlyacc', 'onlyfsr', 'earlyfusion', or 'latefusion' is set to True.")
            raise

        self.dim_z = dim_z # Dimension of directly observable latent variable
        self.fsr_std = fsr_std # Standard deviation for the fsr output reconstruction
        self.fsr_dist = dist.Normal()  # Reconstructed Distribution which is continuous
        self.acc_std = acc_std
        self.acc_dist = dist.Normal()

        # Model-specific
        # distribution family of p(z)
        self.prior_dist = dist.Normal()
        self.q_dist = dist.Normal()
        # hyperparameters for prior p(z)
        self.register_buffer('prior_params', torch.zeros(self.dim_z, 2))
        self.use_cuda = use_cuda
        self.onlyacc = onlyacc
        self.onlyfsr = onlyfsr
        self.earlyfusion = earlyfusion
        self.latefusion = latefusion
        self.first_layer = first_layer
        self.second_layer = second_layer

        if self.use_cuda:
            device = 'cuda'
        else:
            device = 'cpu'

        if self.onlyacc:
            self.encoder = ACCEncoder(latent_dim=dim_z * self.q_dist.nparams, cnn_out_dim=128*7*7, device=device)
            self.decoder = ACCDecoder(latent_dim=dim_z, acc_std=self.acc_std, cnn_out_dim=128*7*7, device=device)

        elif self.onlyfsr:
            self.encoder = FSREncoder(latent_dim=dim_z * self.q_dist.nparams, cnn_out_dim=128*7*7, device=device, first_layer=first_layer, second_layer=second_layer)
            self.decoder = FSRDecoder(latent_dim=dim_z, fsr_std=self.fsr_std, cnn_out_dim=128*7*7, device=device)

        elif self.earlyfusion:
            self.encoder = TactileEFEncoder(latent_dim=dim_z * self.q_dist.nparams, cnn_out_dim=128*7*7, device=device, first_layer=first_layer, second_layer=second_layer)
            self.decoder = TactileEFDecoder(latent_dim=dim_z, fsr_std=self.fsr_std, acc_std=self.acc_std, cnn_out_dim=128*7*7, device=device)

        elif self.latefusion:
            self.encoder = TactileLFEncoder(latent_dim=dim_z * self.q_dist.nparams, fuse_out_dim=128*7*7+128*7*7, device=device, first_layer=first_layer, second_layer=second_layer)
            self.decoder = TactileLFDecoder(latent_dim=dim_z, fsr_std=self.fsr_std, acc_std=self.acc_std, fuse_out_dim=128*7*7+128*7*7, device=device)

        if use_cuda:
            # calling cuda() here will put all the parameters of
            # the encoder and decoder networks into gpu memory
            self.cuda()

    # return prior parameters wrapped in a suitable Variable
    def get_prior_params(self, batch_size=1):
        expanded_size = (batch_size,) + self.prior_params.size()
        prior_params = Variable(self.prior_params.expand(expanded_size))
        return prior_params

    # samples from the model p(x|z)p(z)
    def model_sample(self, batch_size=1):
        # sample from prior (value will be sampled by guide when computing the ELBO)
        prior_params = self.get_prior_params(batch_size)
        zs = self.prior_dist.sample(params=prior_params)
        # decode the latent code z
        x_params = self.decoder.forward(zs)
        return x_params

    # define the guide (i.e. variational distribution) q(z|x)
    def encode(self, fsr, acc):
        # use the encoder to get the parameters used to define q(z|x)
        z_params = self.encoder.forward(fsr, acc).view(fsr.size(0), self.dim_z, self.q_dist.nparams)
        # sample the latent code z
        zs = self.q_dist.sample(params=z_params)
        return zs, z_params

    def decode(self, z):
        fsr_params, acc_params = self.decoder.forward(z)

        fsrs = self.fsr_dist.sample(params=fsr_params) if self.earlyfusion or self.latefusion or self.onlyfsr else None
        accs = self.acc_dist.sample(params=acc_params) if self.earlyfusion or self.latefusion or self.onlyacc else None

        return fsrs, fsr_params, accs, acc_params

##################################################### Y-Space Networks #####################################################

class MLPTransition(nn.Module):
    """
    MLP Transition function to model the non-linear dynamics
    """
    def __init__(self, input_dim, output_dim):
        super(MLPTransition, self).__init__()
        self.output_dim = output_dim
        self.input_dim = input_dim
        self.fc1 = nn.Linear(input_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, output_dim)

        # Setup the non-linearity
        self.act = nn.ReLU()

    def forward(self, x):
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        h = self.fc3(h)
        z = h.view(x.size(0), self.output_dim)
        return z


class LSTMEncode(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMEncode, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        # Weights for input, forget, output, and cell gates
        self.W_i = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.U_i = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_i = nn.Parameter(torch.Tensor(hidden_size))

        self.W_f = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.U_f = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_f = nn.Parameter(torch.Tensor(hidden_size))

        self.W_o = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.U_o = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_o = nn.Parameter(torch.Tensor(hidden_size))

        self.W_c = nn.Parameter(torch.Tensor(input_size, hidden_size))
        self.U_c = nn.Parameter(torch.Tensor(hidden_size, hidden_size))
        self.b_c = nn.Parameter(torch.Tensor(hidden_size))

        # Fully connected layer for output
        self.fc = nn.Linear(hidden_size, output_size)
        self.act = nn.Sigmoid()
        self.init_weights()

    def init_weights(self):
        # Initialize weights
        for name, param in self.named_parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.zeros_(param)

    def forward(self, x_t, hidden=None):
        h_t, c_t = hidden
        i_t = torch.sigmoid(x_t @ self.W_i + h_t @ self.U_i + self.b_i)
        f_t = torch.sigmoid(x_t @ self.W_f + h_t @ self.U_f + self.b_f)
        o_t = torch.sigmoid(x_t @ self.W_o + h_t @ self.U_o + self.b_o)
        c_tilde_t = torch.tanh(x_t @ self.W_c + h_t @ self.U_c + self.b_c)
        c_t = f_t * c_t + i_t * c_tilde_t
        h_t = o_t * torch.tanh(c_t)
        x_t = self.fc(h_t)

        return x_t, (h_t, c_t)