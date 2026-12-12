import importlib
import pytest


def test_registry_and_normalization_helpers():
    network = importlib.import_module('wimogen.network')
    normalization = importlib.import_module('wimogen.normalization')

    model = network.build_model('cnn_transformer', hidden_dim=64, num_layers=2)
    assert model.__class__.__name__ == 'SimpleDiTMLP'
    assert model.model_family == 'cnn_transformer'

    x = [[[[1.0, 2.0], [3.0, 4.0]]]]
    normalized = normalization.normalize_csi(x, mean=0.0, std=1.0, mode='channel_std')
    assert normalized.shape == (1, 1, 2, 2)

    restored = normalization.denormalize_csi(normalized, mean=0.0, std=1.0, mode='channel_std')
    assert restored.shape == normalized.shape


def test_pose_physics_features_are_finite():
    torch = importlib.import_module('torch')
    physics = importlib.import_module('wimogen.physics')
    pose = torch.randn(13, 3)
    features = physics.pose_motion_features(pose - 0.1, pose, pose + 0.2)
    assert features.shape == (13, physics.POSE_PHYSICS_DIM)
    assert torch.isfinite(features).all()


def test_ablation_model_options():
    torch = importlib.import_module('torch')
    network = importlib.import_module('wimogen.network')
    model = network.build_model(
        'ablation_cnn_transformer',
        hidden_dim=64,
        num_layers=2,
        use_refiner=False,
        use_physics_film_gate=False,
    )
    assert model.refiner is None
    assert all(not block.use_physics_film_gate for block in model.blocks)

    x = torch.randn(2, 2, 10, 56)
    output = model.refine(x)
    assert output is x


def test_finetune_checkpoint_load_and_encoder_freeze(tmp_path):
    torch = importlib.import_module("torch")
    network = importlib.import_module("wimogen.network")
    finetune = importlib.import_module("wimogen.finetune")
    config = dict(
        model="cnn_transformer",
        hidden_dim=64,
        num_layers=1,
        n_heads=8,
        use_refiner=True,
        use_physics_film_gate=True,
    )
    source = network.build_model("cnn_transformer", hidden_dim=64, num_layers=1)
    path = tmp_path / "source.pt"
    torch.save(
        dict(
            state_dict=source.state_dict(),
            architecture_version=network.ARCHITECTURE_VERSION,
            prediction_type="epsilon",
            model_config=config,
            norm_mode="channel_std",
            csi_mean=torch.zeros(2, 1, 1),
            csi_std=torch.ones(2, 1, 1),
            use_filter=True,
            epoch=10,
        ),
        path,
    )
    restored = network.build_model("cnn_transformer", hidden_dim=64, num_layers=1)
    checkpoint, mean, std = finetune.load_finetune_checkpoint(
        path, restored, config, "channel_std", True
    )
    assert checkpoint["epoch"] == 10
    assert mean.shape == std.shape == (2, 1, 1)
    finetune.freeze_condition_encoders(restored)
    for name in ("image_enc", "pose_enc", "state_enc", "cond_proj"):
        assert all(not parameter.requires_grad for parameter in getattr(restored, name).parameters())
    restored.train()
    finetune.keep_condition_encoders_in_eval(restored)
    assert not restored.image_enc.training and restored.blocks.training
    assert all(parameter.requires_grad for parameter in restored.blocks.parameters())
    assert finetune.trainable_parameters(restored)

    wrong = dict(config, hidden_dim=128)
    with pytest.raises(ValueError, match="configuration"):
        finetune.load_finetune_checkpoint(path, restored, wrong, "channel_std", True)
