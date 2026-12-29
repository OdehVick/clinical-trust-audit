"""
Clean-room PyTorch implementation of CUAA (Cross-Domain Uncertainty-Aware Attention)
and its parameter-matched deterministic ungated control for Paper B (Audit 1).

Faithful to Adeyi et al., Applied Soft Computing 203 (2026) 116044:
  - Differentiable rib-suppression module (~0.32M params) gated by a fixed lung-field prior
  - ResNet-50 backbone with Squeeze-and-Excitation channel attention + spatial attention
  - Variational bottleneck (mu, logvar) -> inverse-std modulated latent attention (alpha_k / sigma_k)
  - Dual-branch head: cardiomegaly classifier + heteroscedastic reconstruction decoder
  - Post-training intervention hooks: learned, clamp_1, clamp_mean, permute, oracle
"""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class DifferentiableRibSuppression(nn.Module):
    """Lightweight (~0.32M param) differentiable rib-suppression module with fixed lung-field prior."""

    def __init__(self, in_channels: int = 3, hidden: int = 64, gamma: float = 0.5):
        super().__init__()
        self.gamma = gamma
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden * 2, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # Fixed population-average bilateral lung-field prior (224x224), broadcastable to input size
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 224), torch.linspace(-1.0, 1.0, 224), indexing="ij"
        )
        left_lung = torch.exp(-(((xx + 0.38) / 0.28) ** 2 + ((yy + 0.05) / 0.55) ** 2))
        right_lung = torch.exp(-(((xx - 0.38) / 0.28) ** 2 + ((yy + 0.05) / 0.55) ** 2))
        prior = torch.clamp(left_lung + right_lung, 0.0, 1.0).unsqueeze(0).unsqueeze(0)
        self.register_buffer("lung_prior", prior)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self.net(x)
        prior = F.interpolate(self.lung_prior, size=x.shape[-2:], mode="bilinear", align_corners=False)
        eff_mask = mask * prior
        x_supp = x * (1.0 - self.gamma * eff_mask)
        return x_supp, eff_mask


class ChannelSpatialAttention(nn.Module):
    """Squeeze-and-Excitation channel attention + convolutional spatial attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = f * self.se(f)
        avg_out = torch.mean(f, dim=1, keepdim=True)
        max_out, _ = torch.max(f, dim=1, keepdim=True)
        sp_mask = self.spatial(torch.cat([avg_out, max_out], dim=1))
        return f * sp_mask, sp_mask


class HeteroscedasticDecoder(nn.Module):
    """Lightweight decoder reconstructing 56x56 grayscale image + per-pixel log-variance."""

    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 7 * 7)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.recon_head = nn.Conv2d(16, 1, kernel_size=3, padding=1)
        self.logvar_head = nn.Conv2d(16, 1, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.relu(self.fc(z)).view(-1, 128, 7, 7)
        h = self.deconv(h)
        recon = torch.sigmoid(self.recon_head(h))
        logvar = torch.clamp(self.logvar_head(h), min=-6.0, max=4.0)
        return recon, logvar


class CUAAModel(nn.Module):
    """
    Cross-Domain Uncertainty-Aware Attention (CUAA) with built-in test-time
    intervention hooks on the latent standard deviation sigma_k.
    """

    def __init__(self, latent_dim: int = 256, pretrained: bool = True, gamma: float = 0.5):
        super().__init__()
        self.latent_dim = latent_dim
        self.rib_supp = DifferentiableRibSuppression(in_channels=3, hidden=64, gamma=gamma)
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])  # (B, 2048, 7, 7)
        self.cs_attn = ChannelSpatialAttention(2048, reduction=16)
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc_mu = nn.Linear(2048, latent_dim)
        self.fc_logvar = nn.Linear(2048, latent_dim)
        self.latent_attn = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
        self.decoder = HeteroscedasticDecoder(latent_dim=latent_dim)

    def forward(
        self,
        x: torch.Tensor,
        sigma_mode: str = "learned",
        train_mean_sigma: Optional[torch.Tensor] = None,
        oracle_sigma: Optional[torch.Tensor] = None,
        perm_seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        x_supp, rib_mask = self.rib_supp(x)
        feat = self.encoder(x_supp)
        feat_ref, sp_mask = self.cs_attn(feat)
        pooled = self.pool(feat_ref).flatten(1)

        mu = self.fc_mu(pooled)
        logvar = torch.clamp(self.fc_logvar(pooled), min=-8.0, max=4.0)
        sigma_learned = torch.exp(0.5 * logvar)

        if self.training:
            z = mu + sigma_learned * torch.randn_like(sigma_learned)
        else:
            z = mu

        # Select effective sigma for uncertainty-modulated latent attention
        if sigma_mode == "learned":
            sigma_eff = sigma_learned
        elif sigma_mode == "clamp_1":
            sigma_eff = torch.ones_like(sigma_learned)
        elif sigma_mode == "clamp_mean":
            assert train_mean_sigma is not None
            sigma_eff = train_mean_sigma.to(sigma_learned.device).expand_as(sigma_learned)
        elif sigma_mode == "permute":
            g = torch.Generator(device="cpu").manual_seed(perm_seed)
            perm = torch.randperm(sigma_learned.shape[0], generator=g).to(sigma_learned.device)
            sigma_eff = sigma_learned[perm]
        elif sigma_mode == "oracle":
            assert oracle_sigma is not None
            sigma_eff = oracle_sigma.to(sigma_learned.device).expand_as(sigma_learned)
        else:
            raise ValueError(f"Unknown sigma_mode: {sigma_mode}")

        alpha_raw = F.softmax(self.latent_attn(z), dim=-1)
        inv_weighted = alpha_raw / (sigma_eff + 1e-4)
        alpha_unc = inv_weighted / (inv_weighted.sum(dim=-1, keepdim=True) + 1e-8)
        z_weighted = z * alpha_unc * float(self.latent_dim)  # preserve scale

        logit = self.classifier(z_weighted).squeeze(-1)
        recon, recon_logvar = self.decoder(z_weighted)
        return {
            "logit": logit,
            "mu": mu,
            "logvar": logvar,
            "sigma": sigma_learned,
            "alpha_unc": alpha_unc,
            "recon": recon,
            "recon_logvar": recon_logvar,
            "rib_mask": rib_mask,
            "sp_mask": sp_mask,
            "feat_map": feat_ref,
        }


class CUAACapacityMatchedControl(nn.Module):
    """
    Deterministic capacity-matched control (within +/- 1% of CUAA parameter count):
    identical rib-suppression, ResNet-50, channel/spatial attention, and dual-branch capacity,
    but NO variational bottleneck and NO uncertainty-variance gating.
    """

    def __init__(self, latent_dim: int = 256, pretrained: bool = True, gamma: float = 0.5):
        super().__init__()
        self.latent_dim = latent_dim
        self.rib_supp = DifferentiableRibSuppression(in_channels=3, hidden=64, gamma=gamma)
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.cs_attn = ChannelSpatialAttention(2048, reduction=16)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Match fc_mu + fc_logvar parameter count via two parallel deterministic projections
        self.fc_proj1 = nn.Linear(2048, latent_dim)
        self.fc_proj2 = nn.Linear(2048, latent_dim)
        self.latent_mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, latent_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
        self.decoder = HeteroscedasticDecoder(latent_dim=latent_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_supp, rib_mask = self.rib_supp(x)
        feat = self.encoder(x_supp)
        feat_ref, sp_mask = self.cs_attn(feat)
        pooled = self.pool(feat_ref).flatten(1)

        z = F.relu(self.fc_proj1(pooled) + self.fc_proj2(pooled))
        z = z + self.latent_mlp(z)
        logit = self.classifier(z).squeeze(-1)
        recon, _ = self.decoder(z)
        return {"logit": logit, "recon": recon, "rib_mask": rib_mask, "sp_mask": sp_mask, "feat_map": feat_ref}


def cuaa_loss(
    out: Dict[str, torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    beta_kl: float = 1e-3,
    lambda_recon: float = 0.1,
) -> torch.Tensor:
    """BCE + KL divergence + heteroscedastic image reconstruction loss."""
    bce = F.binary_cross_entropy_with_logits(out["logit"], y.float())
    kl = -0.5 * torch.mean(1.0 + out["logvar"] - out["mu"].pow(2) - out["logvar"].exp())
    target_img = F.interpolate(x.mean(dim=1, keepdim=True), size=out["recon"].shape[-2:], mode="bilinear", align_corners=False)
    # Normalize target to [0, 1]
    t_min = target_img.amin(dim=(-2, -1), keepdim=True)
    t_max = target_img.amax(dim=(-2, -1), keepdim=True)
    target_norm = (target_img - t_min) / (t_max - t_min + 1e-6)
    inv_var = torch.exp(-out["recon_logvar"])
    het_recon = torch.mean(0.5 * inv_var * (target_norm - out["recon"]).pow(2) + 0.5 * out["recon_logvar"])
    return bce + beta_kl * kl + lambda_recon * het_recon


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
