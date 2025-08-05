import numpy as np
import torch
import os
import torch.nn.functional as F

class SoftObjects(object):
    def __init__(self, dataset_params):

        loc = os.path.join('datasets', 'wave_dataset', 'processed', dataset_params[0], dataset_params[1], dataset_params[2]+'.npz')
        self.dataset_zip = np.load(loc)
        fsr = torch.from_numpy(self.dataset_zip['fsr']).float()
        num_int = fsr.shape[0]
        horizon = fsr.shape[1]
        # Upscale FSR for early fusion approach, use GPU
        fsr = fsr.clone().detach().to(dtype=torch.float16, device='cuda')
        fsr = fsr.reshape(-1, 16, 16, 2)
        fsr = fsr.permute(0, 3, 1, 2)  # Channel first
        fsr = F.interpolate(fsr, size=(28, 28), mode='bilinear', align_corners=False)  # Rescale
        fsr = fsr.permute(0, 2, 3, 1)  # Change back
        fsr = fsr.reshape(num_int, horizon, 28, 28, 2)
        self.fsr = fsr.clone().detach().to(dtype=torch.float16, device='cpu')
        del fsr  # Free GPU tensor
        torch.cuda.empty_cache()

        self.acc = torch.from_numpy(self.dataset_zip['acc']).float()
        self.ft = torch.from_numpy(self.dataset_zip['ft']).float()
        self.actions = torch.from_numpy(self.dataset_zip['actions']).float()
        self.labels = torch.from_numpy(self.dataset_zip['labels']).float()

    def __len__(self):
        return self.fsr.size(0)

    def __getitem__(self, index):
        fsr = self.fsr[index].view(75, 28, 28, 2)
        acc = self.acc[index].view(75, 28, 28, 1)
        ft = self.ft[index].view(75, 6)
        action = self.actions[index].view(75, 6)
        label = self.labels[index].view(75, 2)

        return fsr, acc, ft, action, label




