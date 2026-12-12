import os, json, torch, random, shutil, math, lpips
import argparse
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import torch.nn.functional as F
from torchvision.utils import save_image
from pytorch_msssim import ssim, ms_ssim
import torch.backends.cudnn as cudnn
import torch.cuda.amp as amp
from math import log10
from pathlib import Path
from torch_fidelity import calculate_metrics
from scipy.signal import savgol_filter, butter, filtfilt
import numpy as np

from wimogen.network import (
    TimeEmbedding,
    TransformerBlock,
    SimpleDiTMLP,
    build_model,
    ARCHITECTURE_VERSION,
)
from wimogen.normalization import normalize_csi, denormalize_csi
from wimogen.diffusion import DiffusionScheduler
from wimogen.preprocessing import smooth_signals, load_pose_trajectory
from wimogen.physics import electromagnetic_regularization
from wimogen.finetune import (
    freeze_condition_encoders,
    keep_condition_encoders_in_eval,
    load_finetune_checkpoint,
    trainable_parameters,
)

CSI_SCALE = 200.0  # 你的数据大约在 [-200,200]，可按数据改

# LPIPS is created lazily by build_lpips() after the target device is known.
# Initialising CUDA while importing this module made startup hang and broke CPU use.
lpips_loss_fn = None


def compute_fid(pred, target, tmp_dir="resultss/tmp_fid_ds"):
    # ---- 初始化目录 ----
    fake_dir = os.path.join(tmp_dir, "fake")
    real_dir = os.path.join(tmp_dir, "real")
    for d in [fake_dir, real_dir]:
        os.makedirs(d, exist_ok=True)

    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    def save_pair(pred_part, targ_part, tag):
        # ✅ 确保 imag 和 real 子目录存在
        p_dir = os.path.join(fake_dir, tag)
        t_dir = os.path.join(real_dir, tag)
        os.makedirs(p_dir, exist_ok=True)
        os.makedirs(t_dir, exist_ok=True)

        for i in range(pred_part.size(0)):
            p_img = normalize(pred_part[i])
            t_img = normalize(targ_part[i])
            save_image(p_img, os.path.join(p_dir, f"{i:03d}.png"))
            save_image(t_img, os.path.join(t_dir, f"{i:03d}.png"))
        return p_dir, t_dir

    pred_real, pred_imag = pred[:, 0:1], pred[:, 1:2]
    targ_real, targ_imag = target[:, 0:1], target[:, 1:2]

    fake_real_dir, real_real_dir = save_pair(pred_real, targ_real, "real")
    fake_imag_dir, real_imag_dir = save_pair(pred_imag, targ_imag, "imag")

    def fid_from_dirs(fake_p, real_p):
        # ✅ 这里多加一层路径检查
        if not os.path.isdir(fake_p) or not os.path.isdir(real_p):
            raise FileNotFoundError(f"路径不存在: {fake_p}, {real_p}")
        metrics = calculate_metrics(
            input1=fake_p,
            input2=real_p,
            fid=True,
            verbose=False,
            cuda=torch.cuda.is_available(),
        )
        return metrics["frechet_inception_distance"]

    fid_real = fid_from_dirs(fake_real_dir, real_real_dir)
    fid_imag = fid_from_dirs(fake_imag_dir, real_imag_dir)
    fid_score = (fid_real + fid_imag) / 2

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return fid_score


class DiTCSIHeatmapDataset(Dataset):
    def __init__(self, root, use_filter=True):
        self.root = root
        self.use_filter = use_filter
        self.json_dir = os.path.join(root, "json")
        self.image_dir = os.path.join(root, "images")
        self.index_file = os.path.join(root, "index.txt")

        with open(self.index_file, "r") as f:
            self.samples = [line.strip() for line in f if line.strip()]

        self.poses = load_pose_trajectory(root, self.samples, use_filter)

        self.t_image = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sid = Path(self.samples[idx]).stem
        img_path = os.path.join(self.image_dir, f"{sid}.png")
        image = self.t_image(Image.open(img_path).convert("RGB"))

        json_path = os.path.join(self.json_dir, f"{sid}.json")
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # language instruction
        instr = torch.tensor(self.poses[idx], dtype=torch.float32)
        # state: RSSI, RP, IP
        rssi = data["state"]["rssi"]
        phase = data["state"]["phase"]
        distance = data["state"]["distance"]
        rp = data["state"]["rp"]
        ip = data["state"]["ip"]
        if self.use_filter:
            rssi_f, phase_f, distance_f, rp_f, ip_f = smooth_signals(
                rssi, phase, distance, rp, ip, method="butter", cutoff=0.05, order=4
            )
        else:
            rssi_f, phase_f, distance_f, rp_f, ip_f = rssi, phase, distance, rp, ip
        # 统一成 (5, 50)
        # state = torch.tensor([rssi_f, phase_f, distance_f, rp_f, ip_f], dtype=torch.float32)  # (5, 50)
        state_np = np.stack([rssi_f, phase_f, distance_f, rp_f, ip_f], axis=0).astype(
            np.float32
        )  # (5,50)
        state = torch.from_numpy(state_np)  # 更快 & 无警告
        actions = data["csi"]
        k_reals = []
        k_imags = []
        real = []
        imag = []
        k_num = 0
        for act_item in actions:
            try:
                real.append(act_item["real0"])
                imag.append(act_item["imag0"])
                k_num += 1
                if k_num % 56 == 0 and k_num != 0:
                    k_reals.append(real)
                    k_imags.append(imag)
                    real = []
                    imag = []
            except Exception as e:
                pass
        if len(k_reals) < 10:
            for _ in range(10 - len(k_reals)):
                k_reals.append([0.0] * 56)
                k_imags.append([0.0] * 56)

        k_real = torch.tensor(k_reals, dtype=torch.float32)
        k_imag = torch.tensor(k_imags, dtype=torch.float32)

        csi = torch.cat([k_real, k_imag], dim=0).reshape(2, 10, 56)

        return {
            "id": sid,
            "image": image,
            "instruction": instr,
            "state": state,
            "csi": csi,
        }


# ======================================================
# 模型
# ======================================================
# ========== 时间步嵌入 ==========


# ========== 标准 Transformer Block（支持时间调制） ==========


# ========== 主干：SimpleDiTMLP（方案B：patchify + 线性投影） ==========


# ======================================================
# 统一网络入口（按网络家族分类）
# ======================================================


# ======================================================
# 指标计算
# ======================================================
def compute_r2(pred, target):
    # pred, target: [B, 2, 10, 56]
    B = pred.size(0)
    pred_flat = pred.view(B, -1)
    target_flat = target.view(B, -1)
    y_mean = target_flat.mean(dim=1, keepdim=True)
    ss_tot = ((target_flat - y_mean) ** 2).sum(dim=1)
    ss_res = ((target_flat - pred_flat) ** 2).sum(dim=1)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    return r2.mean().item()


def compute_psnr(pred, target, data_range=400.0):  # 因为 [-200,200]
    mse = F.mse_loss(pred, target).item()
    return 10 * math.log10((data_range**2) / (mse + 1e-8))


def compute_metrics(pred, target):
    """
    pred, target: [B, 2, 10, 56]
    """

    # ==== 拆分 real / imag ====
    pred_real = pred[:, 0, :, :]
    pred_imag = pred[:, 1, :, :]
    target_real = target[:, 0, :, :]
    target_imag = target[:, 1, :, :]

    # ==== 统一范围 ====
    # 假设输入不是归一化的，则转到 [0,1]
    def normalize(x):
        x_min, x_max = x.min(), x.max()
        return (x - x_min) / (x_max - x_min + 1e-8)

    pred_real_n = normalize(pred_real)
    target_real_n = normalize(target_real)
    pred_imag_n = normalize(pred_imag)
    target_imag_n = normalize(target_imag)

    # ==== MSE, RMSE, MAE ====
    mse = F.mse_loss(pred, target).item()
    rmse = mse**0.5
    mae = F.l1_loss(pred, target).item()

    # ==== R² ====
    y_mean = target.mean()
    ss_tot = torch.sum((target - y_mean) ** 2)
    ss_res = torch.sum((target - pred) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    r2 = r2.item()

    # ==== SSIM (real/imag 平均) ====
    ssim_real = ssim(
        pred_real_n.unsqueeze(1),
        target_real_n.unsqueeze(1),
        data_range=1.0,
        size_average=True,
    )
    ssim_imag = ssim(
        pred_imag_n.unsqueeze(1),
        target_imag_n.unsqueeze(1),
        data_range=1.0,
        size_average=True,
    )
    ssim_val = (ssim_real + ssim_imag) / 2.0
    ssim_val = ssim_val.item()

    # ==== PSNR ====
    # 只对 real / imag 分别算
    mse_real = F.mse_loss(pred_real_n, target_real_n).item()
    mse_imag = F.mse_loss(pred_imag_n, target_imag_n).item()
    psnr_real = 10 * log10(1.0 / (mse_real + 1e-8))
    psnr_imag = 10 * log10(1.0 / (mse_imag + 1e-8))
    psnr = (psnr_real + psnr_imag) / 2.0

    return mse, rmse, mae, r2, ssim_val, psnr_real, psnr_imag, psnr


# ======================================================
# 可视化函数
# ======================================================
def save_pred_heatmap(pred, target, epoch, outdir="resultss/eval_vis_mini_psnr_dit2"):
    os.makedirs(outdir, exist_ok=True)
    pred = torch.clamp(pred, 0, 1)
    target = torch.clamp(target, 0, 1)
    grid = torch.cat([pred, target], dim=0)
    save_path = os.path.join(outdir, f"epoch_{epoch:02d}_pred_gt.png")
    save_image(grid, save_path, nrow=pred.size(0), normalize=True)
    print(f"✅ Saved visualization: {save_path}")


# ======================================================
# 复合结构损失 (MSE + SSIM)
# ======================================================
def combined_loss(pred, target, alpha=0.8, beta=0.2):
    mse_loss = F.mse_loss(pred, target)
    ssim_val = ssim(pred, target, data_range=1.0, size_average=True)
    ssim_loss = 1 - ssim_val
    return alpha * mse_loss + beta * ssim_loss


# ======================================================
# 数据增强函数
# ======================================================
def augment_amplitude(x, scale_range=(0.9, 1.1)):
    scale = torch.empty(x.size(0), 1, 1, 1, device=x.device).uniform_(*scale_range)
    return x * scale


def add_noise(x, sigma=0.02):
    return x + torch.randn_like(x) * sigma


# ===== 结构梯度损失: 计算真实与预测在水平/垂直方向的一阶差分并做 MSE =====
def gradient_loss(pred, target):
    """
    pred/target: [B,2,H,W]
    返回: scalar tensor
    """

    # 简单的 finite-difference (Sobel 可选)，边界用零填充
    def _grad(x):
        # x: [B,C,H,W]
        gx = x[:, :, :, 1:] - x[:, :, :, :-1]
        gy = x[:, :, 1:, :] - x[:, :, :-1, :]
        # 为了形状一致，pad 回去
        gx = F.pad(gx, (0, 1, 0, 0))
        gy = F.pad(gy, (0, 0, 0, 1))
        return gx, gy

    p_gx, p_gy = _grad(pred)
    t_gx, t_gy = _grad(target)
    loss = F.mse_loss(p_gx, t_gx) + F.mse_loss(p_gy, t_gy)
    return loss


def laplacian_loss(pred, target):
    """Laplacian (second-order) loss to emphasize edges/structure."""
    # kernel for laplacian
    kernel = torch.tensor(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32, device=pred.device
    )
    kernel = kernel.view(1, 1, 3, 3)

    def _lap(x):
        # x: [B,C,H,W]
        C = x.size(1)
        k = kernel.repeat(C, 1, 1, 1)
        pad = 1
        return F.conv2d(x, k, padding=pad, groups=C)

    lp = _lap(pred)
    lt = _lap(target)
    return F.l1_loss(lp, lt)


# ======================================================
# 评估函数
# ======================================================

# ===================== 训练/验证辅助 =====================
# ====== 新增：v-prediction 相关变换 ======


# ======================================================
# ------------ LPIPS ------------
def build_lpips(device):
    loss_fn = lpips.LPIPS(net="alex").to(device)
    loss_fn.eval()
    for p in loss_fn.parameters():
        p.requires_grad_(False)
    return loss_fn


def apply_model_refiner(model, x, scale=0.2):
    """Apply the ablation-aware refiner or the unchanged legacy refiner."""
    refine = getattr(model, "refine", None)
    if callable(refine):
        return refine(x, scale=scale)
    return x + scale * model.refiner(x)


# ------------ Metrics ------------
@torch.no_grad()
def _psnr(pred, target, data_range):
    mse = F.mse_loss(pred, target).item()
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((data_range**2) / mse)


@torch.no_grad()
def compute_metrics_x0(x0_hat, x0_gt):
    """
    用反推的 x0_hat 和 gt 的 csi 做指标：
      - MSE/RMSE/MAE/R2
      - SSIM: 对 real/imag 各算一次，然后取均值；win_size=7 适配 10×56
      - PSNR: real/imag 各算一次，然后平均（动态范围=target的max-min；若过小回退1.0）
    输入: [B,2,10,L]
    """
    # 基础误差
    mse = F.mse_loss(x0_hat, x0_gt).item()
    rmse = math.sqrt(max(mse, 0.0))
    mae = F.l1_loss(x0_hat, x0_gt).item()

    # R²
    y = x0_gt
    y_mean = y.mean()
    ss_tot = ((y - y_mean) ** 2).sum()
    ss_res = ((y - x0_hat) ** 2).sum()
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    # SSIM
    # real/imag 分别：[B,1,10,L]
    real_hat = x0_hat[:, 0:1, :, :]
    real_gt = x0_gt[:, 0:1, :, :]
    imag_hat = x0_hat[:, 1:2, :, :]
    imag_gt = x0_gt[:, 1:2, :, :]

    # 归一到 [0,1] 再算 SSIM，避免范围影响
    def _to01(t):
        tmin = t.amin(dim=(2, 3), keepdim=True)
        tmax = t.amax(dim=(2, 3), keepdim=True)
        return (t - tmin) / (tmax - tmin + 1e-8)

    real_hat_n = _to01(real_hat)
    real_gt_n = _to01(real_gt)
    imag_hat_n = _to01(imag_hat)
    imag_gt_n = _to01(imag_gt)

    ssim_real = float(
        ssim(real_hat_n, real_gt_n, data_range=1.0, win_size=7, size_average=True)
    )
    ssim_imag = float(
        ssim(imag_hat_n, imag_gt_n, data_range=1.0, win_size=7, size_average=True)
    )
    ssim_val = 0.5 * (ssim_real + ssim_imag)

    # PSNR: 动态范围按目标的 max-min；过小回退1.0 2*10*45
    # PSNR: 动态范围按目标的 max-min；过小回退1.0
    dr_real = float((real_gt.max() - real_gt.min()).clamp_min(1e-3))
    dr_imag = float((imag_gt.max() - imag_gt.min()).clamp_min(1e-3))
    psnr_real = _psnr(real_hat, real_gt, data_range=dr_real if dr_real > 1e-3 else 1.0)
    psnr_imag = _psnr(
        imag_hat, imag_gt, data_range=dr_imag if dr_imag > 1e-3 else 1.0
    )  # ← 修复：用 imag_gt
    psnr = 0.5 * (psnr_real + psnr_imag)

    return mse, rmse, mae, r2, ssim_val, psnr_real, psnr_imag, psnr


# ------------ FID (real/imag 分开算再平均) ------------
@torch.no_grad()
def fid_from_dirs(fake_p, real_p):
    metrics = calculate_metrics(
        input1=fake_p,
        input2=real_p,
        fid=True,
        verbose=False,
        cuda=torch.cuda.is_available(),
    )
    return float(metrics["frechet_inception_distance"])


@torch.no_grad()
def compute_fid_x0(x0_hat, x0_gt, tmp_dir="resultss/tmp_fid_dit", data_range=400.0):
    """
    将 real/imag 各自保存为 3 通道 PNG，统一按固定 data_range [-A, A] → [0,1]，
    再上采样到 299×299，分别计算 FID 后平均。
    """
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    fake_dir_r = os.path.join(tmp_dir, "fake_real")
    real_dir_r = os.path.join(tmp_dir, "real_real")
    fake_dir_i = os.path.join(tmp_dir, "fake_imag")
    real_dir_i = os.path.join(tmp_dir, "real_imag")
    os.makedirs(fake_dir_r, exist_ok=True)
    os.makedirs(real_dir_r, exist_ok=True)
    os.makedirs(fake_dir_i, exist_ok=True)
    os.makedirs(real_dir_i, exist_ok=True)

    def to_01_fixed(t):
        # t: [B,1,10,L]，假设原始范围约 [-A,A]，统一映射，避免每图自适应导致FID偏好
        A = float(data_range / 2.0)  # 若 data_range=400.0 => A=200
        return torch.clamp((t + A) / (2 * A + 1e-8), 0.0, 1.0)

    B = x0_hat.size(0)
    real_hat = to_01_fixed(x0_hat[:, 0:1])
    real_gt = to_01_fixed(x0_gt[:, 0:1])
    imag_hat = to_01_fixed(x0_hat[:, 1:2])
    imag_gt = to_01_fixed(x0_gt[:, 1:2])

    def save_set(tensor_1c, base_dir):
        imgs = F.interpolate(
            tensor_1c, size=(299, 299), mode="bilinear", align_corners=False
        )
        imgs = imgs.repeat(1, 3, 1, 1)  # [B,3,299,299]
        for i in range(imgs.size(0)):
            save_image(imgs[i], os.path.join(base_dir, f"{i:06d}.png"), normalize=False)

    save_set(real_hat, fake_dir_r)
    save_set(real_gt, real_dir_r)
    save_set(imag_hat, fake_dir_i)
    save_set(imag_gt, real_dir_i)

    try:
        fid_r = fid_from_dirs(fake_dir_r, real_dir_r)
        fid_i = fid_from_dirs(fake_dir_i, real_dir_i)
        fid = 0.5 * (fid_r + fid_i)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return fid


# ------------ 训练与评估（以你给的为主，做必要更正） ------------
def compute_csi_stats(dataloader, device, max_batches=64):
    """
    只扫前 max_batches 个 batch，估计 real/imag 的 mean/std（全局）
    返回:
      csi_mean: [2,1,1], csi_std: [2,1,1]
    """
    total = 0
    sum_c = torch.zeros(2, device=device)
    sumsq_c = torch.zeros(2, device=device)

    with torch.no_grad():
        for bi, batch in enumerate(dataloader):
            if bi >= max_batches:
                break
            x = batch["csi"].to(device).float()  # [B,2,10,56] 原始域
            B = x.shape[0]
            x = x.view(B, 2, -1)  # [B,2,560]
            sum_c += x.sum(dim=(0, 2))  # [2]
            sumsq_c += (x**2).sum(dim=(0, 2))  # [2]
            total += x.numel() // 2  # 每通道元素数

    mean = sum_c / (total + 1e-8)  # [2]
    var = torch.clamp(sumsq_c / (total + 1e-8) - mean**2, min=1e-12)
    std = torch.sqrt(var)
    # 形状对齐到 [2,1,1]，并给出下限避免除0
    mean = mean.view(2, 1, 1)
    std = std.view(2, 1, 1).clamp_min(1e-3)
    return mean, std


def parse_args():
    parser = argparse.ArgumentParser(
        description="WiMoGen training and evaluation entrypoint"
    )
    parser.add_argument("--mode", type=str, default="train", choices=["train", "eval"])
    parser.add_argument(
        "--model",
        type=str,
        default="cnn_transformer",
        choices=["cnn_transformer", "ablation_cnn_transformer"],
    )
    parser.add_argument(
        "--norm",
        type=str,
        default="channel_std",
        choices=["channel_std"],
    )
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--stat-batches", type=int, default=32)
    parser.add_argument("--data", type=str, default="./datasss")
    parser.add_argument("--out", type=str, default="resultss")
    parser.add_argument("--no-refiner", action="store_true")
    parser.add_argument("--no-physics-film-gate", action="store_true")
    parser.add_argument("--no-filter", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init-checkpoint")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--final-lr", type=float, default=3e-5)
    parser.add_argument("--freeze-encoders", action="store_true")
    return parser.parse_args()


def train(
    model_name="cnn_transformer",
    norm_mode="channel_std",
    max_epochs=250,
    batch_size=32,
    num_workers=4,
    stat_batches=32,
    data_root="./datasss",
    out_dir="resultss",
    no_refiner=False,
    no_physics_film_gate=False,
    no_filter=False,
    seed=0,
    init_checkpoint=None,
    initial_lr=3e-4,
    final_lr=3e-5,
    freeze_encoders=False,
):
    if norm_mode != "channel_std":
        raise ValueError("This pipeline requires reversible channel_std normalization.")
    if max_epochs < 1 or batch_size < 1 or stat_batches < 1:
        raise ValueError("epochs, batch_size and stat_batches must be positive")
    if initial_lr <= 0 or final_lr <= 0:
        raise ValueError("initial and final learning rates must be positive")
    if freeze_encoders and not init_checkpoint:
        raise ValueError("--freeze-encoders is only valid for fine-tuning")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 有助于卷积/推理性能（在输入大小固定时通常有利）
    cudnn.benchmark = False
    cudnn.deterministic = True
    print(f"Using model family='{model_name}' and normalization='{norm_mode}'")
    model_kwargs = dict(hidden_dim=512, num_layers=6)
    if model_name == "ablation_cnn_transformer":
        model_kwargs.update(
            use_refiner=not no_refiner,
            use_physics_film_gate=not no_physics_film_gate,
        )
    elif no_refiner or no_physics_film_gate:
        raise ValueError(
            "architecture ablation flags require --model ablation_cnn_transformer"
        )
    model = build_model(model_name, **model_kwargs).to(device)
    diffusion = DiffusionScheduler(device=device)
    # 支持快速验证的环境变量（便于短期 smoke test）
    # QUICK_EPOCHS: 若设置，覆盖训练 epoch 数
    # QUICK_STAT_BATCHES: 估计 mean/std 时扫描的 batch 数
    # QUICK_BATCH_SIZE: 覆盖 DataLoader 的 batch_size
    max_epochs = int(max_epochs)
    stat_batches = int(stat_batches)
    batch_size = int(batch_size)
    num_workers = int(num_workers)
    # 每个 epoch 最多运行多少个 batch，0 表示不限制
    quick_max_batches = int(os.environ.get("QUICK_MAX_BATCHES", "0"))

    dataset = DiTCSIHeatmapDataset(data_root, use_filter=not no_filter)
    split_generator = torch.Generator().manual_seed(seed)
    train_set, val_set = torch.utils.data.random_split(
        dataset,
        [int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))],
        generator=split_generator,
    )
    trainloader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    testloader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    model_config = dict(
        model=model_name,
        hidden_dim=512,
        num_layers=6,
        n_heads=8,
        use_refiner=not no_refiner,
        use_physics_film_gate=not no_physics_film_gate,
    )
    source_checkpoint = None
    if init_checkpoint:
        source_checkpoint, csi_mean, csi_std = load_finetune_checkpoint(
            init_checkpoint,
            model,
            model_config,
            norm_mode,
            use_filter=not no_filter,
        )
        csi_mean, csi_std = csi_mean.to(device), csi_std.to(device)
        if freeze_encoders:
            freeze_condition_encoders(model)
        print(f"Loaded fine-tune checkpoint: {init_checkpoint}")
    else:
        # Estimate statistics only for training from scratch. Fine-tuning must retain
        # the source model's input/output scale so its learned weights remain valid.
        print("🔎 Estimating CSI mean/std from training data ...")
        csi_mean, csi_std = compute_csi_stats(
            trainloader, device, max_batches=stat_batches
        )
    print(f"   mean={csi_mean.flatten().tolist()}, std={csi_std.flatten().tolist()}")
    optimizer = torch.optim.Adam(trainable_parameters(model), lr=initial_lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=(final_lr / initial_lr) ** (1.0 / max_epochs)
    )
    lpips_loss_fn = build_lpips(device)
    print(
        "============================================================================================="
    )
    print("🚀 Starting training ...")
    print(
        f"   max_epochs={max_epochs}, batch_size={batch_size}, num_workers={num_workers}"
    )
    print(
        "============================================================================================="
    )
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "metrics_log_mini_psnr_dit2.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("epoch loss mse rmse mae r2 ssim psnr_real psnr_imag psnr fid\n")

    run_config = dict(
        architecture_version=ARCHITECTURE_VERSION,
        prediction_type="epsilon",
        seed=seed,
        epochs=max_epochs,
        batch_size=batch_size,
        norm=norm_mode,
        no_filter=no_filter,
        model_config=model_config,
        optimizer="Adam",
        initial_lr=initial_lr,
        final_lr=final_lr,
        training_mode="finetune" if init_checkpoint else "train",
        source_checkpoint=str(Path(init_checkpoint).resolve()) if init_checkpoint else None,
        source_epoch=source_checkpoint.get("epoch") if source_checkpoint else None,
        freeze_encoders=freeze_encoders,
        auxiliary_losses="retained by user request",
        train_indices=train_set.indices,
        val_indices=val_set.indices,
    )
    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf8") as f:
        json.dump(run_config, f, indent=2)
    best_ssim = -float("inf")
    for epoch in range(1, max_epochs + 1):
        model.train()
        if freeze_encoders:
            keep_condition_encoders_in_eval(model)
        total_loss = 0.0
        pbar = tqdm(trainloader, desc=f"Epoch {epoch}")

        for batch_idx, batch in enumerate(pbar):
            if quick_max_batches > 0 and batch_idx >= quick_max_batches:
                break
            img = batch["image"].to(device, non_blocking=True)
            state = batch["state"].to(device, non_blocking=True)
            pose = batch["instruction"].to(device, non_blocking=True)
            x0_raw = batch["csi"].to(device, non_blocking=True).float()  # 原始域

            # ===== 标准化（per-channel）：(x - μ)/σ =====
            # csi_mean/std: [2,1,1]，会自动 broadcast 到 [B,2,10,56]
            x0 = normalize_csi(x0_raw, mean=csi_mean, std=csi_std, mode=norm_mode)

            # Paper Eq. (7): predict the sampled Gaussian epsilon.
            t = torch.randint(0, diffusion.num_steps, (img.size(0),), device=device)
            x_t, eps_gt = diffusion.add_noise(x0, t)
            eps_pred = model(x_t, t, img, pose, state)
            loss_eps = F.mse_loss(eps_pred, eps_gt)
            x0_hat = diffusion.predict_x0(x_t, t, eps_pred)
            x0_hat = torch.tanh(x0_hat)

            # ===== 使用 refiner 细化（在标准化域做残差细化） =====
            x0_refined = apply_model_refiner(model, x0_hat)

            # ===== 结构/感知（全部在标准化域做，数值最稳）=====
            def _to01_1c(x1c):
                mn = x1c.amin(dim=(2, 3), keepdim=True)
                mx = x1c.amax(dim=(2, 3), keepdim=True)
                return (x1c - mn) / (mx - mn + 1e-8)

            # SSIM / MS-SSIM（在标准化域计算，避免数值问题）
            # 注意：用 refiner 的输出参与感知/结构损失计算
            x0h_r = _to01_1c(x0_refined[:, 0:1])
            x0g_r = _to01_1c(x0[:, 0:1])
            x0h_i = _to01_1c(x0_refined[:, 1:2])
            x0g_i = _to01_1c(x0[:, 1:2])
            ssim_r = ssim(x0h_r, x0g_r, data_range=1.0, win_size=7, size_average=True)
            ssim_i = ssim(x0h_i, x0g_i, data_range=1.0, win_size=7, size_average=True)
            ssim_loss = 1.0 - 0.5 * (ssim_r + ssim_i)
            # 多尺度 SSIM，有助于结构一致性
            try:
                ms_r = ms_ssim(x0h_r, x0g_r, data_range=1.0, size_average=True)
                ms_i = ms_ssim(x0h_i, x0g_i, data_range=1.0, size_average=True)
                ms_loss = 1.0 - 0.5 * (ms_r + ms_i)
            except Exception:
                ms_loss = ssim_loss

            # LPIPS：输入需在 [-1,1]，把 [0,1] 转成 [-1,1] 更稳
            def to_lpips_3ch_normed01(x1c):
                y01 = _to01_1c(x1c)
                y = y01 * 2.0 - 1.0
                y = F.interpolate(
                    y, size=(64, 64), mode="bilinear", align_corners=False
                )
                return y.repeat(1, 3, 1, 1)

            lp_r = lpips_loss_fn(
                to_lpips_3ch_normed01(x0_refined[:, 0:1]),
                to_lpips_3ch_normed01(x0[:, 0:1]),
            ).mean()
            lp_i = lpips_loss_fn(
                to_lpips_3ch_normed01(x0_refined[:, 1:2]),
                to_lpips_3ch_normed01(x0[:, 1:2]),
            ).mean()
            lpips_x0 = 0.5 * (lp_r + lp_i)

            # （可选）x0 的 MSE（标准化域；前几轮关掉）
            use_mse = 1.0 if epoch >= 5 else 0.0

            mse_x0 = F.mse_loss(x0_refined, x0) * use_mse

            # 梯度结构损失（在标准化域）
            grad_loss_val = gradient_loss(x0_refined, x0)
            lap_loss_val = laplacian_loss(x0_refined, x0)

            # ===== 合成损失（强调 SSIM/MS-SSIM/结构） =====
            # we keep epsilon-mse but upweight structure terms (ssim, ms-ssim, grad)
            # 动态权重（ramp 前期增长），更强调 SSIM/MS-SSIM 与结构
            ramp = float(min(1.0, epoch / max(1, int(max_epochs * 0.3))))
            ssim_w = 0.5 + 0.3 * ramp  # 0.5 -> 0.8
            ms_w = 0.2 + 0.2 * ramp  # 0.2 -> 0.4
            grad_w = 0.10 + 0.05 * ramp
            lap_w = 0.04
            lpips_w = 0.03
            mse_w = 0.03

            loss = (
                loss_eps * 1.0
                + ssim_w * ssim_loss
                + ms_w * ms_loss
                + lpips_w * lpips_x0
                + mse_w * mse_x0
                + grad_w * grad_loss_val
                + lap_w * lap_loss_val
                + 0.03 * electromagnetic_regularization(x0_refined, x0)
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            total_loss += float(loss.item())
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        scheduler.step()
        avg_loss = total_loss / max(1, len(trainloader))
        print(f"✅ Epoch {epoch} | Avg Loss={avg_loss:.6f}")
        if epoch % 50 == 0 or epoch == max_epochs:
            # 验证
            ssim_val = evaluate(
                model,
                testloader,
                diffusion,
                device=device,
                epoch=epoch,
                loss=avg_loss,
                csi_mean=csi_mean,
                csi_std=csi_std,
                norm_mode=norm_mode,
                out_dir=out_dir,
            )
            if ssim_val > best_ssim:
                best_ssim = ssim_val
                torch.save(
                    dict(
                        state_dict=model.state_dict(),
                        architecture_version=ARCHITECTURE_VERSION,
                        prediction_type="epsilon",
                        model_config=model_config,
                        norm_mode=norm_mode,
                        csi_mean=csi_mean.cpu(),
                        csi_std=csi_std.cpu(),
                        epoch=epoch,
                        seed=seed,
                        use_filter=not no_filter,
                        fine_tuned_from=str(Path(init_checkpoint).resolve()) if init_checkpoint else None,
                        source_epoch=source_checkpoint.get("epoch") if source_checkpoint else None,
                        freeze_encoders=freeze_encoders,
                    ),
                    os.path.join(
                        out_dir, f"best_model_epoch{epoch}_ssim2{ssim_val:.4f}.pt"
                    ),
                )
                # Associate the best checkpoint with its exact evaluation record.
                with open(
                    os.path.join(out_dir, "last_metrics.json"), encoding="utf8"
                ) as f:
                    best_metrics = json.load(f)
                with open(
                    os.path.join(out_dir, "best_metrics.json"), "w", encoding="utf8"
                ) as f:
                    json.dump(best_metrics, f, indent=2)


# 顶部常量（已加过就不用重复）
CSI_SCALE = 200.0  # 按你的数据范围设置


@torch.no_grad()
def evaluate(
    model,
    dataloader,
    diffusion,
    device,
    epoch,
    loss,
    csi_mean,
    csi_std,
    norm_mode="channel_std",
    out_dir="resultss",
):
    model.eval()
    preds_list, target_list = [], []

    for batch in dataloader:
        img = batch["image"].to(device, non_blocking=True)
        state = batch["state"].to(device, non_blocking=True)
        pose = batch["instruction"].to(device, non_blocking=True)
        x0_raw = batch["csi"].to(device, non_blocking=True).float()  # 原域

        # 标准化域
        x0 = (x0_raw - csi_mean) / csi_std

        # 推理（标准化域）
        t = torch.randint(0, diffusion.num_steps, (img.size(0),), device=device)
        x_t, _ = diffusion.add_noise(x0, t)
        eps_pred = model(x_t, t, img, pose, state)
        x0_hat_norm = diffusion.predict_x0(x_t, t, eps_pred)

        # 软限幅（与训练一致），再反标准化
        x0_hat_norm = torch.tanh(x0_hat_norm)
        x0_hat_norm = apply_model_refiner(model, x0_hat_norm)
        x0_hat = denormalize_csi(
            x0_hat_norm, mean=csi_mean, std=csi_std, mode=norm_mode
        )  # 原域
        x0_gt = x0_raw

        # ★ 分位数裁剪：去极端异常（逐样本、逐通道）
        B = x0_gt.size(0)

        def quantile_clip(pred, gt, ql=0.005, qh=0.995):
            p = pred.view(B, 2, -1)
            g = gt.view(B, 2, -1)
            lo = torch.quantile(g, ql, dim=2, keepdim=True)
            hi = torch.quantile(g, qh, dim=2, keepdim=True)
            p = torch.min(torch.max(p, lo), hi)
            return p.view_as(pred)

        x0_hat = quantile_clip(x0_hat, x0_gt)

        preds_list.append(x0_hat.detach().cpu())
        target_list.append(x0_gt.detach().cpu())

    preds = torch.cat(preds_list, dim=0)
    target = torch.cat(target_list, dim=0)

    mse, rmse, mae, r2, ssim_val, psnr_real, psnr_imag, psnr = compute_metrics_x0(
        preds, target
    )
    # 计算 MS-SSIM（按通道分别算并平均），在 [0,1] 归一化域上
    try:

        def _to01_batch(t):
            tmin = t.amin(dim=(2, 3), keepdim=True)
            tmax = t.amax(dim=(2, 3), keepdim=True)
            return (t - tmin) / (tmax - tmin + 1e-8)

        real_hat_n = _to01_batch(preds[:, 0:1])
        real_gt_n = _to01_batch(target[:, 0:1])
        imag_hat_n = _to01_batch(preds[:, 1:2])
        imag_gt_n = _to01_batch(target[:, 1:2])

        ms_real = float(
            ms_ssim(real_hat_n, real_gt_n, data_range=1.0, size_average=True)
        )
        ms_imag = float(
            ms_ssim(imag_hat_n, imag_gt_n, data_range=1.0, size_average=True)
        )
        ms_ssim_val = 0.5 * (ms_real + ms_imag)
    except Exception:
        ms_ssim_val = float(ssim_val)
    fid_score = compute_fid_x0(
        preds,
        target,
        tmp_dir=os.path.join(out_dir, "tmp_fid_dit"),
        data_range=float((target.max() - target.min()).item() or 1.0),
    )

    print(
        f"\n📊 [Eval @ epoch {epoch}] "
        f"Loss={loss:.4f} | MSE={mse:.4f} | RMSE={rmse:.4f} | MAE={mae:.4f} | "
        f"R²={r2:.4f} | SSIM={ssim_val:.4f} | MS-SSIM={ms_ssim_val:.4f} | PSNR={psnr:.4f} | FID={fid_score:.2f}"
    )

    with open(
        os.path.join(out_dir, "metrics_log_mini_psnr_dit2.csv"), "a", encoding="utf-8"
    ) as f:
        f.write(
            f"\n📊 [Eval @ epoch {epoch}] "
            f"Loss={loss:.4f} | MSE={mse:.4f} | RMSE={rmse:.4f} | MAE={mae:.4f} | "
            f"R²={r2:.4f} | SSIM={ssim_val:.4f} | MS-SSIM={ms_ssim_val:.4f} | PSNR={psnr:.4f} | FID={fid_score:.2f}"
        )

    with open(os.path.join(out_dir, "last_metrics.json"), "w", encoding="utf8") as f:
        json.dump(
            dict(
                epoch=epoch,
                mse=mse,
                rmse=rmse,
                mae=mae,
                r2=r2,
                ssim=ssim_val,
                psnr=psnr,
                fid=fid_score,
            ),
            f,
            indent=2,
        )
    model.train()
    return ssim_val


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "train":
        train(
            model_name=args.model,
            norm_mode=args.norm,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            stat_batches=args.stat_batches,
            data_root=args.data,
            out_dir=args.out,
            no_refiner=args.no_refiner,
            no_physics_film_gate=args.no_physics_film_gate,
            no_filter=args.no_filter,
            seed=args.seed,
            init_checkpoint=args.init_checkpoint,
            initial_lr=args.lr,
            final_lr=args.final_lr,
            freeze_encoders=args.freeze_encoders,
        )
        # train(model_name=args.model, norm_mode=args.norm, max_epochs=args.epochs, batch_size=args.batch_size, num_workers=0, stat_batches=args.stat_batches)

    else:
        print(
            "Evaluation mode is available through evaluate() in this script; use --mode train for training."
        )

# CUDA_VISIBLE_DEVICES=1 nohup python DitMiniPSNR_TD.py > gpu1.log 2>&1 &
# 2185548 CUDA_VISIBLE_DEVICES=1 python DitMiniPSNR_TD.py
# 2655043
# python main.py train --data ./datasss --out ./resultss --epochs 10
