from numbers import Number
import torch.nn.functional as F
import math
import torch
import os


def save_checkpoint(state, save, epoch):
    if not os.path.exists(save):
        os.makedirs(save)
    filename = os.path.join(save, 'checkpt-%04d.pth' % epoch)
    torch.save(state, filename)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class RunningAverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, momentum=0.97):
        self.momentum = momentum
        self.reset()

    def reset(self):
        self.val = None
        self.avg = 0

    def update(self, val):
        if self.val is None:
            self.avg = val
        else:
            self.avg = self.avg * self.momentum + val * (1 - self.momentum)
        self.val = val


def isnan(tensor):
    return (tensor != tensor)


def logsumexp(value, dim=None, keepdim=False):
    """Numerically stable implementation of the operation

    value.exp().sum(dim, keepdim).log()
    """
    if dim is not None:
        m, _ = torch.max(value, dim=dim, keepdim=True)
        value0 = value - m
        if keepdim is False:
            m = m.squeeze(dim)
        return m + torch.log(torch.sum(torch.exp(value0),
                                       dim=dim, keepdim=keepdim))
    else:
        m = torch.max(value)
        sum_exp = torch.sum(torch.exp(value - m))
        if isinstance(sum_exp, Number):
            return m + math.log(sum_exp)
        else:
            return m + torch.log(sum_exp)


def triplet_loss(anchor, positive, negative, margin=1.0):
    pos_dist = torch.sum((anchor - positive) ** 2, dim=-1)
    neg_dist = torch.sum((anchor - negative) ** 2, dim=-1)

    # Enforce margin: pos_dist should be smaller than neg_dist by a margin
    return F.relu(pos_dist - neg_dist + margin).mean()


def generate_triplets(x, labels):
    """
    Generate triplets (anchor, positive, negative) from the latent space z.
    z: Latent representations (batch_size, latent_dim)
    labels: Class labels for the batch (batch_size)
    """
    labels_equal = labels.unsqueeze(1) == labels.unsqueeze(0)
    labels_not_equal = ~labels_equal

    # Sample positive and negative indices
    positive_indices = labels_equal.float().multinomial(1).squeeze()
    negative_indices = labels_not_equal.float().multinomial(1).squeeze()

    # Gather positive and negative examples based on indices
    positive_x = x[positive_indices]
    negative_x = x[negative_indices]

    return x, positive_x, negative_x