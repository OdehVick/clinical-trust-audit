"""
Clean-room PyTorch implementation for Paper B:
  - Audit 2: CardioNet+ (ECG + CXR + EHR/KG tri-modal fusion with meta-learned patient-specific
    modality weighting + cross-modal Transformer), its capacity-matched ungated concatenation control,
    and decision-level late-fusion unimodal predictors.
  - Audit 4 (Paper F folded in): Structural Modality Absence (ECG + EHR + naturally absent CXR)
    comparing Presence-Only, Quality/Presence Gate, Content Gate, Capacity-Matched Concatenation,
    and Decision-Level Late Fusion.

All models expose frozen test-time intervention hooks:
  gate_mode in {'learned', 'clamp_uniform', 'clamp_mean', 'clamp_zero', 'permute', 'oracle'}
"""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalityEncoderMLP(nn.Module):
    """Projects pre-extracted or tabular modality features to a shared d-dim embedding space."""

    def __init__(self, in_dim: int, embed_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CardioNetPlusAudit(nn.Module):
    """
    Clean-room CardioNet+ (Audit 2) & Structural Absence Gated Fusion (Audit 4).
    Inputs:
      - x_ecg: (B, d_ecg)  [e.g., 12-lead ECG encoder embedding or morphological summary]
      - x_cxr: (B, d_cxr)  [e.g., ResNet-50 CXR embedding, zeroed if absent]
      - x_ehr: (B, d_ehr)  [structured EHR + comorbidity/ontology KG features]
      - avail_mask: (B, 3) binary availability indicators [r_ecg, r_cxr, r_ehr]
      - qual_desc:  (B, 3) quality/completeness descriptors [q_ecg, q_cxr, q_ehr]
    gate_type:
      - 'meta_content' (CardioNet+ patient-specific meta-weighting from embeddings + availability)
      - 'quality_only' (Audit 4 quality/presence gate depending ONLY on avail_mask & qual_desc)
    """

    def __init__(
        self,
        d_ecg: int,
        d_cxr: int,
        d_ehr: int,
        embed_dim: int = 128,
        n_heads: int = 4,
        gate_type: str = "meta_content",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.gate_type = gate_type

        self.enc_ecg = ModalityEncoderMLP(d_ecg, embed_dim)
        self.enc_cxr = ModalityEncoderMLP(d_cxr, embed_dim)
        self.enc_ehr = ModalityEncoderMLP(d_ehr, embed_dim)

        # Learned missing-modality placeholder tokens (for Audit 4 structural CXR absence)
        self.miss_tokens = nn.Parameter(torch.zeros(3, embed_dim))
        nn.init.normal_(self.miss_tokens, std=0.02)

        # Cross-modal Transformer over the 3 modality tokens
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 2,
            dropout=0.2, activation="gelu", batch_first=True,
        )
        self.xmodal_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)

        # Meta-learned patient-specific modality weighting network
        if gate_type == "meta_content":
            self.gate_net = nn.Sequential(
                nn.Linear(embed_dim * 3 + 6, 128),
                nn.GELU(),
                nn.Linear(128, 3),
            )
        elif gate_type == "quality_only":
            self.gate_net = nn.Sequential(
                nn.Linear(6, 64),
                nn.GELU(),
                nn.Linear(64, 3),
            )
        else:
            raise ValueError(f"Unknown gate_type: {gate_type}")

        self.head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        x_ecg: torch.Tensor,
        x_cxr: torch.Tensor,
        x_ehr: torch.Tensor,
        avail_mask: torch.Tensor,
        qual_desc: torch.Tensor,
        gate_mode: str = "learned",
        train_mean_w: Optional[torch.Tensor] = None,
        oracle_w: Optional[torch.Tensor] = None,
        perm_seed: int = 0,
    ) -> Dict[str, torch.Tensor]:
        B = x_ecg.shape[0]
        z_ecg = self.enc_ecg(x_ecg)
        z_cxr = self.enc_cxr(x_cxr)
        z_ehr = self.enc_ehr(x_ehr)

        # Replace structurally absent modalities with learned missing tokens
        r0 = avail_mask[:, 0:1]
        r1 = avail_mask[:, 1:2]
        r2 = avail_mask[:, 2:3]
        z_ecg = r0 * z_ecg + (1.0 - r0) * self.miss_tokens[0].unsqueeze(0).expand(B, -1)
        z_cxr = r1 * z_cxr + (1.0 - r1) * self.miss_tokens[1].unsqueeze(0).expand(B, -1)
        z_ehr = r2 * z_ehr + (1.0 - r2) * self.miss_tokens[2].unsqueeze(0).expand(B, -1)

        tokens = torch.stack([z_ecg, z_cxr, z_ehr], dim=1)  # (B, 3, D)
        tokens_att = self.xmodal_transformer(tokens)        # (B, 3, D)

        if self.gate_type == "meta_content":
            g_in = torch.cat([tokens_att.reshape(B, -1), avail_mask, qual_desc], dim=-1)
        else:
            g_in = torch.cat([avail_mask, qual_desc], dim=-1)

        raw_logits = self.gate_net(g_in)
        # Mask unavailable modalities in learned softmax if structural absence applies
        masked_logits = raw_logits.masked_fill(avail_mask < 0.5, -1e4)
        w_learned = F.softmax(masked_logits, dim=-1)  # (B, 3)

        # Post-training intervention hooks
        if gate_mode == "learned":
            w_eff = w_learned
        elif gate_mode == "clamp_uniform":
            w_eff = torch.full_like(w_learned, 1.0 / 3.0)
        elif gate_mode == "clamp_avail_uniform":
            w_eff = avail_mask / (avail_mask.sum(dim=-1, keepdim=True) + 1e-8)
        elif gate_mode == "clamp_mean":
            assert train_mean_w is not None
            w_eff = train_mean_w.to(w_learned.device).expand_as(w_learned)
        elif gate_mode == "permute":
            g = torch.Generator(device="cpu").manual_seed(perm_seed)
            perm = torch.randperm(B, generator=g).to(w_learned.device)
            w_eff = w_learned[perm]
        elif gate_mode == "oracle":
            assert oracle_w is not None
            w_eff = oracle_w.to(w_learned.device)
        else:
            raise ValueError(f"Unknown gate_mode: {gate_mode}")

        fused = (tokens_att * w_eff.unsqueeze(-1)).sum(dim=1)  # (B, D)
        logit = self.head(fused).squeeze(-1)
        return {"logit": logit, "weights": w_learned, "weights_eff": w_eff, "fused": fused}


class TriModalConcatCapacityControl(nn.Module):
    """
    Capacity-matched ungated concatenation control (within +/- 5% of CardioNetPlusAudit params).
    """

    def __init__(self, d_ecg: int, d_cxr: int, d_ehr: int, embed_dim: int = 128, n_heads: int = 4):
        super().__init__()
        self.enc_ecg = ModalityEncoderMLP(d_ecg, embed_dim)
        self.enc_cxr = ModalityEncoderMLP(d_cxr, embed_dim)
        self.enc_ehr = ModalityEncoderMLP(d_ehr, embed_dim)
        self.miss_tokens = nn.Parameter(torch.zeros(3, embed_dim))
        nn.init.normal_(self.miss_tokens, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 2,
            dropout=0.2, activation="gelu", batch_first=True,
        )
        self.xmodal_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 3 + 6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        x_ecg: torch.Tensor,
        x_cxr: torch.Tensor,
        x_ehr: torch.Tensor,
        avail_mask: torch.Tensor,
        qual_desc: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B = x_ecg.shape[0]
        z_ecg = avail_mask[:, 0:1] * self.enc_ecg(x_ecg) + (1.0 - avail_mask[:, 0:1]) * self.miss_tokens[0].unsqueeze(0).expand(B, -1)
        z_cxr = avail_mask[:, 1:2] * self.enc_cxr(x_cxr) + (1.0 - avail_mask[:, 1:2]) * self.miss_tokens[1].unsqueeze(0).expand(B, -1)
        z_ehr = avail_mask[:, 2:3] * self.enc_ehr(x_ehr) + (1.0 - avail_mask[:, 2:3]) * self.miss_tokens[2].unsqueeze(0).expand(B, -1)
        tokens_att = self.xmodal_transformer(torch.stack([z_ecg, z_cxr, z_ehr], dim=1))
        flat = torch.cat([tokens_att.reshape(B, -1), avail_mask, qual_desc], dim=-1)
        return {"logit": self.head(flat).squeeze(-1)}


class UnimodalBranchClassifier(nn.Module):
    """Independent unimodal predictor for decision-level late fusion (proposal commitment)."""

    def __init__(self, in_dim: int, embed_dim: int = 128):
        super().__init__()
        self.enc = ModalityEncoderMLP(in_dim, embed_dim)
        self.head = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.enc(x)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
