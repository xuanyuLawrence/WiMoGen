import torch


def normalize_csi(x, mean=None, std=None, mode='channel_std'):
    """对 CSI 张量做归一化。"""
    x = torch.as_tensor(x, dtype=torch.float32)
    if mode == 'channel_std':
        if mean is None:
            mean = torch.zeros(x.shape[1], dtype=torch.float32, device=x.device)
        if std is None:
            std = torch.ones(x.shape[1], dtype=torch.float32, device=x.device)
        if not torch.is_tensor(mean):
            mean = torch.tensor([mean], dtype=torch.float32, device=x.device)
        if not torch.is_tensor(std):
            std = torch.tensor([std], dtype=torch.float32, device=x.device)
        mean = mean.view(1, -1, 1, 1)
        std = std.view(1, -1, 1, 1)
        return (x - mean) / std.clamp_min(1e-6)
    if mode == 'global_minmax':
        x_min = x.min()
        x_max = x.max()
        return (x - x_min) / (x_max - x_min + 1e-8)
    raise ValueError(f'unsupported normalization mode: {mode}')


def denormalize_csi(x, mean=None, std=None, mode='channel_std'):
    """将归一化后的 CSI 还原。"""
    x = torch.as_tensor(x, dtype=torch.float32)
    if mode == 'channel_std':
        if mean is None:
            mean = torch.zeros(x.shape[1], dtype=torch.float32, device=x.device)
        if std is None:
            std = torch.ones(x.shape[1], dtype=torch.float32, device=x.device)
        if not torch.is_tensor(mean):
            mean = torch.tensor([mean], dtype=torch.float32, device=x.device)
        if not torch.is_tensor(std):
            std = torch.tensor([std], dtype=torch.float32, device=x.device)
        mean = mean.view(1, -1, 1, 1)
        std = std.view(1, -1, 1, 1)
        return x * std + mean
    if mode == 'global_minmax':
        raise NotImplementedError('global_minmax denormalization requires original min/max')
    raise ValueError(f'unsupported normalization mode: {mode}')
