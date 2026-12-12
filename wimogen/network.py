"""WM-DiT: three 128-D modalities, concat projection, memory and physics FiLM."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHITECTURE_VERSION = "paper_epsilon_v1"


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        return self.mlp(t.float().unsqueeze(-1) / 1000.0)


class TransformerBlock(nn.Module):
    def __init__(
        self, dim, n_heads=8, mlp_ratio=4.0, dropout=0.1, use_physics_film_gate=True
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.time_mod = nn.Linear(dim, dim * 2)
        self.use_physics_film_gate = use_physics_film_gate
        self.physics_mod = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * (3 if use_physics_film_gate else 2))
        )

    def forward(self, x, t_emb, physics_emb=None):
        scale, shift = self.time_mod(t_emb).chunk(2, dim=-1)
        x = x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        if physics_emb is not None:
            params = self.physics_mod(physics_emb)
            if self.use_physics_film_gate:
                p_scale, p_shift, p_gate = params.chunk(3, dim=-1)
                gate = torch.sigmoid(p_gate).unsqueeze(1)
            else:
                p_scale, p_shift = params.chunk(2, dim=-1)
                gate = 1.0
            x = x + gate * (x * torch.tanh(p_scale).unsqueeze(1) + p_shift.unsqueeze(1))
        q = self.norm1(x)
        x = x + self.attn(q, q, q, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class SimpleDiTMLP(nn.Module):
    model_family = "cnn_transformer"
    architecture_version = ARCHITECTURE_VERSION

    def __init__(
        self, csi_len=56, hidden_dim=512, num_layers=6, n_heads=8, memory_tokens=4
    ):
        super().__init__()
        self.csi_len, self.hidden_dim = csi_len, hidden_dim
        self.image_enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 128),
        )
        self.pose_enc = nn.Sequential(
            nn.Flatten(), nn.Linear(39, 256), nn.ReLU(), nn.Linear(256, 128)
        )
        self.state_enc = nn.Sequential(
            nn.Flatten(), nn.Linear(250, 256), nn.ReLU(), nn.Linear(256, 128)
        )
        self.cond_proj = nn.Linear(3 * 128, hidden_dim)
        self.patch_H, self.patch_W = 10, 20
        self.patch_embed = nn.Linear(200, hidden_dim)
        self.memory = nn.Parameter(
            torch.randn(1, memory_tokens, hidden_dim) / math.sqrt(hidden_dim)
        )
        self.max_tokens = 32
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_tokens, hidden_dim))
        self.time_emb = TimeEmbedding(hidden_dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(hidden_dim, n_heads) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.token_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 200)
        )
        self.refiner = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 2, 3, padding=1),
        )

    def _patchify_tokens(self, x):
        b, c, h, w = x.shape
        if c != 2 or h != self.patch_H:
            raise ValueError("CSI must have shape [B,2,10,W]")
        w_pad = ((w + self.patch_W - 1) // self.patch_W) * self.patch_W
        x = F.pad(x, (0, w_pad - w))
        patches = F.unfold(
            x.reshape(b * c, 1, h, w_pad), (h, self.patch_W), stride=(h, self.patch_W)
        )
        patches = patches.transpose(1, 2).reshape(b, -1, 200)
        return self.patch_embed(patches), w_pad

    def _reconstruct_from_tokens(self, tokens, w_pad):
        b = tokens.size(0)
        patches = self.token_head(tokens).view(b, 2, w_pad // 20, 10, 20)
        return patches.permute(0, 1, 3, 2, 4).reshape(b, 2, 10, w_pad)[
            ..., : self.csi_len
        ]

    def forward(self, x_t, t, img, pose, state, pose_physics=None):
        # Optional legacy argument is accepted but is not a fourth paper modality.
        h = self.cond_proj(
            torch.cat(
                (self.image_enc(img), self.pose_enc(pose), self.state_enc(state)),
                dim=-1,
            )
        )
        patches, w_pad = self._patchify_tokens(x_t)
        memory = self.memory.expand(x_t.size(0), -1, -1)
        x = torch.cat((h.unsqueeze(1), memory, patches), dim=1)
        if x.size(1) > self.max_tokens:
            raise ValueError("Token sequence exceeds positional embedding capacity")
        x = x + self.pos_emb[:, : x.size(1)]
        time = self.time_emb(t)
        # Paper physics condition derives from scene/pose/propagation embedding h.
        for block in self.blocks:
            x = block(x, time, h)
        return self._reconstruct_from_tokens(
            self.norm(x)[:, 1 + memory.size(1) :], w_pad
        )

    def refine(self, x, scale=0.2):
        return x if self.refiner is None else x + scale * self.refiner(x)


class AblationTransformerBlock(TransformerBlock):
    pass


class AblationSimpleDiTMLP(SimpleDiTMLP):
    model_family = "ablation_cnn_transformer"

    def __init__(
        self,
        csi_len=56,
        hidden_dim=512,
        num_layers=6,
        n_heads=8,
        memory_tokens=4,
        use_refiner=True,
        use_physics_film_gate=True,
    ):
        super().__init__(csi_len, hidden_dim, num_layers, n_heads, memory_tokens)
        self.use_refiner = use_refiner
        self.use_physics_film_gate = use_physics_film_gate
        self.blocks = nn.ModuleList(
            [
                AblationTransformerBlock(
                    hidden_dim, n_heads, use_physics_film_gate=use_physics_film_gate
                )
                for _ in range(num_layers)
            ]
        )
        if not use_refiner:
            self.refiner = None


MODEL_REGISTRY = {
    "cnn_transformer": SimpleDiTMLP,
    "ablation_cnn_transformer": AblationSimpleDiTMLP,
}


def register_model(name, model_class):
    if not isinstance(name, str) or not name or name in MODEL_REGISTRY:
        raise ValueError(f"Invalid or already registered model name: {name}")
    MODEL_REGISTRY[name] = model_class


def available_models():
    return tuple(sorted(MODEL_REGISTRY))


def build_model(model_name="cnn_transformer", **kwargs):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model: {model_name}; available: {available_models()}"
        )
    return MODEL_REGISTRY[model_name](**kwargs)
