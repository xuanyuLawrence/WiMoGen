import os
import json
import math
import shutil
from pathlib import Path
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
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

# Minimal CPU-only inference script for the DiT model
# - Does NOT require CUDA
# - Loads a checkpoint (state_dict) and runs sampling on CPU
# - Saves predictions and prints simple metrics


class DiTCSIHeatmapDataset(Dataset):
    def __init__(self, root, use_filter=True):
        self.root = root
        self.use_filter = use_filter
        self.json_dir = os.path.join(root, "json")
        self.image_dir = os.path.join(root, "images")
        self.index_file = os.path.join(root, "index.txt")
        with open(self.index_file, "r") as f:
            self.samples = [l.strip() for l in f if l.strip()]

        self.poses = load_pose_trajectory(root, self.samples, use_filter)
        self.t_image = transforms.Compose(
            [transforms.Resize((256, 256)), transforms.ToTensor()]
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
        instr = torch.tensor(self.poses[idx], dtype=torch.float32)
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
        state_np = np.stack([rssi_f, phase_f, distance_f, rp_f, ip_f], axis=0).astype(
            np.float32
        )
        state = torch.from_numpy(state_np)
        actions = data["csi"]
        k_reals = []
        k_imags = []
        real = []
        imag = []
        k_num = 0
        for act in actions:
            try:
                real.append(act["real0"])
                imag.append(act["imag0"])
                k_num += 1
                if k_num % 56 == 0 and k_num != 0:
                    k_reals.append(real)
                    k_imags.append(imag)
                    real = []
                    imag = []
            except Exception:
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


# Model and diffusion definitions are shared with training.


def compute_csi_stats(dataloader, device, max_batches=64):
    total = 0
    sum_c = torch.zeros(2, device=device)
    sumsq_c = torch.zeros(2, device=device)
    with torch.no_grad():
        for bi, batch in enumerate(dataloader):
            if bi >= max_batches:
                break
            x = batch["csi"].to(device).float()
            B = x.shape[0]
            x = x.view(B, 2, -1)
            sum_c += x.sum(dim=(0, 2))
            sumsq_c += (x**2).sum(dim=(0, 2))
            total += x.numel() // 2
    mean = sum_c / (total + 1e-8)
    var = torch.clamp(sumsq_c / (total + 1e-8) - mean**2, min=1e-12)
    std = torch.sqrt(var)
    mean = mean.view(2, 1, 1)
    std = std.view(2, 1, 1).clamp_min(1e-3)
    return mean, std


def compute_metrics_x0(x0_hat, x0_gt):
    mse = F.mse_loss(x0_hat, x0_gt).item()
    rmse = math.sqrt(max(mse, 0.0))
    mae = F.l1_loss(x0_hat, x0_gt).item()
    y = x0_gt
    y_mean = y.mean()
    ss_tot = ((y - y_mean) ** 2).sum()
    ss_res = ((y - x0_hat) ** 2).sum()
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    def _to01(t):
        tmin = t.amin(dim=(2, 3), keepdim=True)
        tmax = t.amax(dim=(2, 3), keepdim=True)
        return (t - tmin) / (tmax - tmin + 1e-8)

    real_hat = x0_hat[:, 0:1]
    real_gt = x0_gt[:, 0:1]
    imag_hat = x0_hat[:, 1:2]
    imag_gt = x0_gt[:, 1:2]
    real_hat_n = _to01(real_hat)
    real_gt_n = _to01(real_gt)
    imag_hat_n = _to01(imag_hat)
    imag_gt_n = _to01(imag_gt)
    try:
        from pytorch_msssim import ssim

        ssim_real = float(
            ssim(real_hat_n, real_gt_n, data_range=1.0, win_size=7, size_average=True)
        )
        ssim_imag = float(
            ssim(imag_hat_n, imag_gt_n, data_range=1.0, win_size=7, size_average=True)
        )
        ssim_val = 0.5 * (ssim_real + ssim_imag)
    except Exception:
        ssim_val = 0.0

    def _psnr(pred, target, data_range):
        mse = F.mse_loss(pred, target).item()
        if mse <= 1e-12:
            return 99.0
        return 10.0 * math.log10((data_range**2) / mse)

    dr_real = float((real_gt.max() - real_gt.min()).clamp_min(1e-3))
    dr_imag = float((imag_gt.max() - imag_gt.min()).clamp_min(1e-3))
    psnr_real = _psnr(real_hat, real_gt, data_range=dr_real if dr_real > 1e-3 else 1.0)
    psnr_imag = _psnr(imag_hat, imag_gt, data_range=dr_imag if dr_imag > 1e-3 else 1.0)
    psnr = 0.5 * (psnr_real + psnr_imag)
    return mse, rmse, mae, r2, ssim_val, psnr_real, psnr_imag, psnr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ckpt", type=str, required=True, help="path to model checkpoint (.pt)"
    )
    parser.add_argument("--data", type=str, default="./datasss", help="dataset root")
    parser.add_argument(
        "--out", type=str, default="resultss/infer_cpu", help="output dir"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--steps",
        type=int,
        default=1000,
        help="paper DDPM requires all 1000 sampling steps",
    )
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
    parser.add_argument("--no-refiner", action="store_true")
    parser.add_argument("--no-physics-film-gate", action="store_true")
    parser.add_argument("--no-filter", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.steps != 1000:
        parser.error(
            "Paper DDPM requires --steps 1000; skipped adjacent-step updates are unsupported."
        )

    device = torch.device("cpu")
    os.makedirs(args.out, exist_ok=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if (
        not isinstance(ckpt, dict)
        or ckpt.get("architecture_version") != ARCHITECTURE_VERSION
    ):
        raise ValueError(
            "Checkpoint architecture differs from paper_epsilon_v1; retrain with the aligned code."
        )
    if ckpt.get("prediction_type") != "epsilon":
        raise ValueError("The paper sampler requires an epsilon-prediction checkpoint.")
    config = ckpt["model_config"]
    if args.model != config["model"]:
        parser.error("--model must match the checkpoint model configuration")
    if args.norm != ckpt["norm_mode"]:
        parser.error("--norm must match the training normalization")
    if args.no_filter != (not ckpt["use_filter"]):
        parser.error("--no-filter must match the checkpoint preprocessing")
    if args.no_refiner != (not config["use_refiner"]) or args.no_physics_film_gate != (
        not config["use_physics_film_gate"]
    ):
        parser.error("Ablation flags must match the checkpoint configuration")
    dataset = DiTCSIHeatmapDataset(args.data, use_filter=ckpt["use_filter"])
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    csi_mean, csi_std = ckpt["csi_mean"], ckpt["csi_std"]
    model_kwargs = dict(
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        n_heads=config["n_heads"],
    )
    if config["model"] == "ablation_cnn_transformer":
        model_kwargs.update(
            use_refiner=config["use_refiner"],
            use_physics_film_gate=config["use_physics_film_gate"],
        )
    model = build_model(config["model"], **model_kwargs)
    model.load_state_dict(ckpt["state_dict"], strict=True)

    model.to(device)
    model.eval()

    diffusion = DiffusionScheduler(device="cpu")

    all_preds = []
    all_gts = []
    for batch in loader:
        img = batch["image"].to(device)
        state = batch["state"].to(device)
        pose = batch["instruction"].to(device)
        x0_raw = batch["csi"].to(device).float()
        x0 = normalize_csi(x0_raw, mean=csi_mean, std=csi_std, mode=args.norm)
        shape = x0.shape
        with torch.no_grad():
            pred = diffusion.sample(
                model, img, pose, state, shape=shape, steps=args.steps
            )
            x0_hat_norm = torch.tanh(pred)
            if args.model == "ablation_cnn_transformer":
                x0_hat_norm = model.refine(x0_hat_norm)
            else:
                x0_hat_norm = x0_hat_norm + 0.2 * model.refiner(x0_hat_norm)
            x0_hat = denormalize_csi(
                x0_hat_norm, mean=csi_mean, std=csi_std, mode=args.norm
            )

        all_preds.append(x0_hat.cpu())
        all_gts.append(x0_raw.cpu())

        # prepare per-sample outputs
        images_dir = os.path.join(args.out, "images")
        json_dir = os.path.join(args.out, "json")
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(json_dir, exist_ok=True)

        def tensor_to_image(tensor_2d):
            # tensor_2d: torch.Tensor shape (H,W)
            t = tensor_2d.detach().cpu().numpy()
            mn = float(t.min())
            mx = float(t.max())
            if mx - mn < 1e-6:
                img = (t * 0.0).astype("uint8")
            else:
                img = ((t - mn) / (mx - mn) * 255.0).astype("uint8")
            from PIL import Image

            return Image.fromarray(img)

        for i in range(x0_hat.size(0)):
            sid = batch["id"][i]
            p = x0_hat[i].cpu()  # shape (2, H, W)
            g = x0_raw[i].cpu()

            # save images: real and imag
            real_pred = p[0]
            imag_pred = p[1]
            real_gt = g[0]
            imag_gt = g[1]

            real_pred_img = tensor_to_image(real_pred)
            imag_pred_img = tensor_to_image(imag_pred)
            real_gt_img = tensor_to_image(real_gt)
            imag_gt_img = tensor_to_image(imag_gt)

            real_pred_img.save(os.path.join(images_dir, f"{sid}_pred_real.png"))
            imag_pred_img.save(os.path.join(images_dir, f"{sid}_pred_imag.png"))
            real_gt_img.save(os.path.join(images_dir, f"{sid}_gt_real.png"))
            imag_gt_img.save(os.path.join(images_dir, f"{sid}_gt_imag.png"))

            # save JSON with lists
            json_obj = {
                "id": sid,
                "pred_real": real_pred.flatten().tolist(),
                "pred_imag": imag_pred.flatten().tolist(),
                "gt_real": real_gt.flatten().tolist(),
                "gt_imag": imag_gt.flatten().tolist(),
            }
            with open(
                os.path.join(json_dir, f"{sid}.json"), "w", encoding="utf-8"
            ) as jf:
                json.dump(json_obj, jf, ensure_ascii=False)

            # also keep the original torch save for debugging
            save_path = os.path.join(args.out, f"{sid}_pred_gt.pt")
            # torch.save({'pred': p, 'gt': g}, save_path)

    preds = torch.cat(all_preds, dim=0)
    gts = torch.cat(all_gts, dim=0)
    mse, rmse, mae, r2, ssim_val, psnr_real, psnr_imag, psnr = compute_metrics_x0(
        preds, gts
    )
    print("\nInference summary (CPU):")
    print(
        f"MSE={mse:.4f} RMSE={rmse:.4f} MAE={mae:.4f} R2={r2:.4f} SSIM={ssim_val:.4f} PSNR={psnr:.4f}"
    )
    # torch.save({'preds': preds, 'gts': gts}, os.path.join(args.out, 'preds_gts_cpu.pt'))


if __name__ == "__main__":
    main()
# python inference_cpu.py --ckpt ./model.pt --data /path/to/datasss --out resultss/infer_cpu --batch-size 2 --steps 1000
