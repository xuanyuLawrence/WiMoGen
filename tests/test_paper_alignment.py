import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from scipy.signal import butter, filtfilt

from wimogen.network import build_model
from wimogen.diffusion import DiffusionScheduler
from wimogen.preprocessing import smooth_signals, load_pose_trajectory
from wimogen.pipeline import build_parser


def test_paper_model_shape_and_condition_sources():
    model = build_model(hidden_dim=64, num_layers=2).eval()
    captured = {}
    for name in ("image_enc", "pose_enc", "state_enc"):

        def hook(module, args, output, name=name):
            captured[name] = output.shape

        getattr(model, name).register_forward_hook(hook)
    x = torch.randn(2, 2, 10, 56)
    prediction = model(
        x,
        torch.tensor([0, 999]),
        torch.randn(2, 3, 64, 64),
        torch.randn(2, 13, 3),
        torch.randn(2, 5, 50),
    )
    assert prediction.shape == x.shape
    assert all(shape == (2, 128) for shape in captured.values())
    assert model.cond_proj.in_features == 384
    assert model.memory.shape == (1, 4, 64)
    prediction.square().mean().backward()
    assert model.blocks[0].physics_mod[1].weight.grad.abs().sum() > 0
    assert model.cond_proj.weight.grad.abs().sum() > 0


def test_patch_padding_preserves_real_and_imag_order():
    model = build_model(hidden_dim=64, num_layers=1)
    model.patch_embed = nn.Identity()
    model.token_head = nn.Identity()
    x = torch.arange(2 * 2 * 10 * 56.0).reshape(2, 2, 10, 56)
    tokens, width = model._patchify_tokens(x)
    assert tokens.shape == (2, 6, 200)
    assert width == 60
    torch.testing.assert_close(model._reconstruct_from_tokens(tokens, width), x)


def test_epsilon_reconstruction_and_auxiliary_gradient():
    scheduler = DiffusionScheduler()
    x0 = torch.randn(3, 2, 10, 56, dtype=torch.float64)
    t = torch.tensor([0, 499, 999])
    xt, eps = scheduler.add_noise(x0, t)
    recovered = scheduler.predict_x0(xt, t, eps)
    torch.testing.assert_close(recovered, x0, atol=1e-7, rtol=1e-7)
    eps_pred = (eps + 0.1).requires_grad_()
    recovered = scheduler.predict_x0(xt, t, eps_pred)
    recovered.square().mean().backward()
    assert eps_pred.grad is not None
    assert torch.isfinite(eps_pred.grad).all()
    assert eps_pred.grad.abs().sum() > 0


def test_sampler_uses_every_step_and_rejects_unsupported_skips():
    scheduler = DiffusionScheduler(num_steps=12)
    seen = []

    def model(x, t, *condition):
        seen.append(int(t[0]))
        return torch.zeros_like(x)

    x = scheduler.sample(model, None, None, None, (1, 2, 10, 56))
    assert seen == list(range(11, -1, -1))
    assert torch.isfinite(x).all()
    with pytest.raises(ValueError, match="requires 12 steps"):
        scheduler.sample(model, None, None, None, (1, 2, 10, 56), steps=4)
    # Final step is deterministic even though intermediate steps are stochastic.
    x = torch.randn(1, 2, 10, 56)
    a = scheduler.p_sample_step(model, x, torch.tensor([0]), None, None, None)
    b = scheduler.p_sample_step(model, x, torch.tensor([0]), None, None, None)
    torch.testing.assert_close(a, b)


def test_filter_parameters_and_pose_time_axis(tmp_path):
    x = np.random.default_rng(0).normal(size=50)
    actual = smooth_signals(x, x, x, x, x, cutoff=0.05, order=4)[0]
    b, a = butter(4, 0.05, btype="low")
    np.testing.assert_allclose(actual, filtfilt(b, a, x))
    (tmp_path / "json").mkdir()
    samples = []
    for i in range(14):
        samples.append(str(i))
        # Two adjacent sessions must not be smoothed across their boundary.
        pose = np.full((13, 3), 0 if i < 7 else 100, dtype=float)
        (tmp_path / "json" / f"{i}.json").write_text(
            json.dumps({"instruction": pose.tolist(), "meta": {"sequence_id": i // 7}})
        )
    smooth = load_pose_trajectory(tmp_path, samples, True)
    raw = load_pose_trajectory(tmp_path, samples, False)
    np.testing.assert_allclose(smooth, raw, atol=1e-5)


def test_paper_cli_defaults():
    args = build_parser().parse_args(["train"])
    assert args.epochs == 250 and args.batch_size == 32 and args.seed == 0
    args = build_parser().parse_args(["train", "--seeds", "0", "1", "2"])
    assert args.seeds == [0, 1, 2]
    args = build_parser().parse_args(["infer", "--ckpt", "unused.pt"])
    assert args.steps == 1000
    args = build_parser().parse_args(["finetune", "--ckpt", "source.pt"])
    assert args.epochs == 50 and args.lr == 3e-5 and args.final_lr == 3e-6


def test_training_and_inference_share_scheduler_and_filters():
    import DitMiniPSNR_TD as train
    import inference_cpu as infer

    assert train.DiffusionScheduler is infer.DiffusionScheduler
    assert train.smooth_signals is infer.smooth_signals
    assert train.load_pose_trajectory is infer.load_pose_trajectory


def test_default_backbone_forward():
    model = build_model().eval()
    assert len(model.blocks) == 6
    assert model.hidden_dim == 512
    assert model.blocks[0].attn.num_heads == 8
    with torch.no_grad():
        x = model(
            torch.randn(1, 2, 10, 56),
            torch.tensor([500]),
            torch.randn(1, 3, 256, 256),
            torch.randn(1, 13, 3),
            torch.randn(1, 5, 50),
        )
    assert x.shape == (1, 2, 10, 56) and torch.isfinite(x).all()


def test_training_checkpoint_round_trip_with_synthetic_data(tmp_path, monkeypatch):
    import DitMiniPSNR_TD as train
    import inference_cpu as infer
    from PIL import Image
    import lpips

    data = tmp_path / "data"
    (data / "json").mkdir(parents=True)
    (data / "images").mkdir()
    rng = np.random.default_rng(7)
    for i in range(4):
        Image.fromarray(np.full((64, 64, 3), 40 + i, dtype=np.uint8)).save(
            data / "images" / f"{i}.png"
        )
        record = dict(
            instruction=rng.normal(size=(13, 3)).tolist(),
            state={
                k: rng.normal(size=50).tolist()
                for k in ("rssi", "phase", "distance", "rp", "ip")
            },
            csi=[
                dict(real0=float(r), imag0=float(im))
                for r, im in rng.normal(size=(560, 2))
            ],
        )
        (data / "json" / f"{i}.json").write_text(json.dumps(record))
    (data / "index.txt").write_text("0.json\n1.json\n2.json\n3.json\n")
    a = train.DiTCSIHeatmapDataset(str(data))[0]
    b = infer.DiTCSIHeatmapDataset(str(data))[0]
    for key in ("image", "instruction", "state", "csi"):
        torch.testing.assert_close(a[key], b[key])

    # Exercise the real loss graph without downloading pretrained AlexNet/Inception.
    def random_lpips(device):
        net = lpips.LPIPS(net="alex", pnet_rand=True, verbose=False).to(device).eval()
        for parameter in net.parameters():
            parameter.requires_grad_(False)
        return net

    monkeypatch.setattr(train, "build_lpips", random_lpips)
    monkeypatch.setattr(train, "compute_fid_x0", lambda *args, **kwargs: 0.0)
    monkeypatch.setenv("QUICK_MAX_BATCHES", "1")
    output = tmp_path / "run"
    train.train(
        max_epochs=1,
        batch_size=2,
        num_workers=0,
        stat_batches=1,
        data_root=str(data),
        out_dir=str(output),
        seed=0,
    )
    checkpoints = list(output.glob("*.pt"))
    assert len(checkpoints) == 1
    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=True)
    assert checkpoint["prediction_type"] == "epsilon"
    restored = build_model()
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
    assert checkpoint["csi_mean"].shape == (2, 1, 1)
    assert (output / "run_config.json").exists()
    assert (output / "best_metrics.json").exists()


def test_three_seed_command_and_aggregation(tmp_path, monkeypatch):
    from wimogen import pipeline

    seen = []

    def worker(command):
        seed = int(command[command.index("--seed") + 1])
        output = Path(command[command.index("--out") + 1])
        output.mkdir(parents=True)
        seen.append(seed)
        metrics = {
            name: float(seed + 1)
            for name in ("mse", "rmse", "mae", "r2", "ssim", "psnr", "fid")
        }
        (output / "best_metrics.json").write_text(json.dumps(metrics))
        return 0

    monkeypatch.setattr(pipeline, "_run_worker", worker)
    assert (
        pipeline.run_pipeline(
            ["train", "--seeds", "0", "1", "2", "--out", str(tmp_path)]
        )
        == 0
    )
    assert seen == [0, 1, 2]
    summary = json.loads((tmp_path / "seed_summary.json").read_text())
    assert summary["aggregate"]["mae"] == {"mean": 2.0, "std": 1.0}


def test_exponential_learning_rate_endpoints():
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.Adam([parameter], lr=3e-4)
    schedule = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.1 ** (1 / 250))
    assert optimizer.param_groups[0]["lr"] == 3e-4
    for _ in range(250):
        optimizer.step()
        schedule.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(3e-5)


def test_cpu_fid_does_not_request_cuda(monkeypatch):
    import DitMiniPSNR_TD as train

    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def calculate(**kwargs):
        seen.append(kwargs)
        return {"frechet_inception_distance": 1.5}

    monkeypatch.setattr(train, "calculate_metrics", calculate)
    assert train.fid_from_dirs("fake", "real") == 1.5
    assert seen[0]["cuda"] is False


def test_cli_rejects_irreversible_normalization():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--norm", "global_minmax"])
