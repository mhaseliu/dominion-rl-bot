"""2-layer Transformer policy-value network for 2-player Dominion (18 tokens: 17 piles + 1 global).

Uses global Card-ID embeddings (`pile_card_ids: [B, 17]`) plus per-card static & dynamic features so
the same architecture is permutation-invariant over arbitrary 10-card Base Set 2E kingdoms.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import dominion_env as _de

    NUM_PILES = int(_de.NUM_PILES)
    NUM_ACTIONS = int(_de.NUM_ACTIONS)
    PILE_FEAT_DIM = int(_de.PILE_FEAT_DIM)
    GLOBAL_FEAT_DIM = int(_de.GLOBAL_FEAT_DIM)
except Exception:
    NUM_PILES = 17
    NUM_ACTIONS = 18
    PILE_FEAT_DIM = 31
    GLOBAL_FEAT_DIM = 28

DEFAULT_CARD_VOCAB_SIZE = 64


@dataclass
class ModelConfig:
    num_piles: int = NUM_PILES
    pile_feat_dim: int = PILE_FEAT_DIM
    global_feat_dim: int = GLOBAL_FEAT_DIM
    card_vocab_size: int = DEFAULT_CARD_VOCAB_SIZE
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    ffn_dim: int = 512
    arch: str = "sdpa"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        fields = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        # Preserve backwards compatibility with older checkpoints saved before `arch="sdpa"`.
        if "arch" not in fields:
            fields["arch"] = "legacy"
        return cls(**fields)


def resolve_device(requested: str = "auto") -> torch.device:
    req = requested.lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def autocast_context(device: torch.device, precision: str = "fp32"):
    prec = precision.lower()
    if prec == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if prec == "bf16" else torch.float16
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    if device.type == "cpu" and prec == "bf16":
        return torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)
    return nullcontext()


def unwrap_model(model: nn.Module) -> "DominionTransformer":
    """Return the underlying DominionTransformer when wrapped by torch.compile."""
    return getattr(model, "_orig_mod", model)


@torch.no_grad()
def act_with_model(
    model: nn.Module,
    pile_feats: torch.Tensor,
    global_feats: torch.Tensor,
    legal_mask: torch.Tensor,
    deterministic: bool = False,
    generator: Optional[torch.Generator] = None,
    pile_card_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run action selection via `model(...)` (`__call__`) so `torch.compile` wrappers stay active."""
    raw_logits, value = model(pile_feats, global_feats, pile_card_ids=pile_card_ids)
    probs, log_probs, entropy = masked_policy_stats(raw_logits, legal_mask)
    if deterministic:
        masked_logits = raw_logits.float().masked_fill(~legal_mask.bool(), float("-inf"))
        action = masked_logits.argmax(dim=-1)
    else:
        if generator is not None and generator.device.type != probs.device.type:
            action = (
                torch.multinomial(probs.to(generator.device), num_samples=1, generator=generator)
                .squeeze(-1)
                .to(probs.device)
            )
        else:
            action = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    log_prob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    return action, log_prob, value.float(), entropy


def masked_policy_stats(
    raw_logits: torch.Tensor, legal_mask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact masked probabilities, log-probabilities, and NaN-free entropy.

    Illegal actions receive exact 0.0 probability and exact 0.0 gradient.
    """
    mask = legal_mask.bool()
    logits_f32 = raw_logits.float()
    masked_logits = logits_f32.masked_fill(~mask, float("-inf"))
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.where(mask, log_probs.exp(), torch.zeros_like(log_probs))
    safe_log_probs = torch.where(mask, log_probs, torch.zeros_like(log_probs))
    entropy = -(probs * safe_log_probs).sum(dim=-1)
    return probs, log_probs, entropy


class PreLNTransformerBlock(nn.Module):
    """Fast Pre-LN Transformer block using fused QKV projection and PyTorch SDPA."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        b, s, d = h.shape
        qkv = self.qkv(h).reshape(b, s, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(b, s, d)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h2), approximate="tanh"))
        return x


class DominionTransformer(nn.Module):
    def __init__(self, cfg: Optional[ModelConfig] = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg

        self.pile_proj = nn.Linear(c.pile_feat_dim, c.d_model)
        self.card_id_emb = nn.Embedding(c.card_vocab_size, c.d_model)
        self.global_proj = nn.Linear(c.global_feat_dim, c.d_model)
        self.global_bias = nn.Parameter(torch.zeros(1, 1, c.d_model))

        if c.arch == "sdpa":
            self.blocks = nn.ModuleList(
                [PreLNTransformerBlock(c.d_model, c.n_heads, c.ffn_dim) for _ in range(c.n_layers)]
            )
            self.encoder = None
        else:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=c.d_model,
                nhead=c.n_heads,
                dim_feedforward=c.ffn_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=c.n_layers,
                enable_nested_tensor=False,
            )
            self.blocks = None
        self.final_norm = nn.LayerNorm(c.d_model)

        # Pointer logits: 17 supply piles scored from pile tokens; Pass scored from global token.
        self.pile_policy_head = nn.Linear(c.d_model, 1)
        self.pass_policy_head = nn.Linear(c.d_model, 1)

        # Unbounded scalar value head predicting P(win) - P(loss) in [-1, 1].
        self.value_head = nn.Sequential(
            nn.Linear(c.d_model, c.d_model // 2),
            nn.GELU(),
            nn.Linear(c.d_model // 2, 1),
        )

        self.register_buffer(
            "default_pile_indices", torch.arange(c.num_piles, dtype=torch.long), persistent=False
        )
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.card_id_emb.weight, std=0.02)
        nn.init.normal_(self.global_bias, std=0.02)
        # Small policy head init for near-uniform initial exploration
        nn.init.orthogonal_(self.pile_policy_head.weight, gain=0.01)
        nn.init.zeros_(self.pile_policy_head.bias)
        nn.init.orthogonal_(self.pass_policy_head.weight, gain=0.01)
        nn.init.zeros_(self.pass_policy_head.bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=0.1)
        nn.init.zeros_(self.value_head[-1].bias)

    def encode(
        self,
        pile_feats: torch.Tensor,
        global_feats: torch.Tensor,
        pile_card_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return contextualized [B, 18, d_model] token representations."""
        if pile_card_ids is None:
            card_emb = self.card_id_emb(self.default_pile_indices).unsqueeze(0)
        else:
            card_emb = self.card_id_emb(pile_card_ids.long())
        pile_tokens = self.pile_proj(pile_feats) + card_emb
        global_token = self.global_proj(global_feats).unsqueeze(1) + self.global_bias
        tokens = torch.cat([pile_tokens, global_token], dim=1)
        if self.blocks is not None:
            h = tokens
            for blk in self.blocks:
                h = blk(h)
            return self.final_norm(h)
        return self.final_norm(self.encoder(tokens))

    def forward(
        self,
        pile_feats: torch.Tensor,
        global_feats: torch.Tensor,
        pile_card_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (raw_logits [B, 18], value [B])."""
        h = self.encode(pile_feats, global_feats, pile_card_ids=pile_card_ids)
        pile_h = h[:, : self.cfg.num_piles, :]
        glob_h = h[:, self.cfg.num_piles, :]

        pile_logits = self.pile_policy_head(pile_h).squeeze(-1)  # [B, 17]
        pass_logit = self.pass_policy_head(glob_h)  # [B, 1]
        raw_logits = torch.cat([pile_logits, pass_logit], dim=-1)  # [B, 18]
        value = self.value_head(glob_h).squeeze(-1)  # [B]
        return raw_logits, value

    def predict_value(
        self,
        pile_feats: torch.Tensor,
        global_feats: torch.Tensor,
        pile_card_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.encode(pile_feats, global_feats, pile_card_ids=pile_card_ids)
        glob_h = h[:, self.cfg.num_piles, :]
        return self.value_head(glob_h).squeeze(-1)

    @torch.no_grad()
    def act(
        self,
        pile_feats: torch.Tensor,
        global_feats: torch.Tensor,
        legal_mask: torch.Tensor,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
        pile_card_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or argmax) legal actions and return (action, log_prob, value, entropy)."""
        raw_logits, value = self.forward(pile_feats, global_feats, pile_card_ids=pile_card_ids)
        probs, log_probs, entropy = masked_policy_stats(raw_logits, legal_mask)
        if deterministic:
            masked_logits = raw_logits.float().masked_fill(~legal_mask.bool(), float("-inf"))
            action = masked_logits.argmax(dim=-1)
        else:
            if generator is not None and generator.device.type != probs.device.type:
                action = (
                    torch.multinomial(probs.to(generator.device), num_samples=1, generator=generator)
                    .squeeze(-1)
                    .to(probs.device)
                )
            else:
                action = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        log_prob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, log_prob, value.float(), entropy

    def evaluate_actions(
        self,
        pile_feats: torch.Tensor,
        global_feats: torch.Tensor,
        legal_mask: torch.Tensor,
        actions: torch.Tensor,
        pile_card_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate (log_prob, value, entropy) for stored transitions during PPO updates."""
        raw_logits, value = self.forward(pile_feats, global_feats, pile_card_ids=pile_card_ids)
        _, log_probs, entropy = masked_policy_stats(raw_logits, legal_mask)
        action_log_prob = log_probs.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)
        return action_log_prob, value.float(), entropy
