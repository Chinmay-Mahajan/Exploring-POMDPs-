"""Pre-LayerNorm Causal Transformer Actor-Critic for POMDP control.

Architecture Overview (explicitly auditable, no black-box RL wrappers)
----------------------------------------------------------------------
At each step tau in a context window of length K (e.g., K=16 or 32):
    1. Input token:  x_tau = concat([o_tau, a_{tau-1}, r_{tau-1}])
                     shape: [B, K, obs_dim + act_dim + 1]
                     (a_{-1} and r_{-1} are zero-padded at episode start).
    2. Embedding:    h_0 = Linear(token_dim -> d_model)(x) + pos_embed[:, :K, :]
    3. Backbone:     N stacked Pre-LN Transformer blocks:
                        h <- h + MHA(LN(h), attn_mask=causal_and_episode_mask)
                        h <- h + MLP(LN(h))
                     Pre-LN is critical in RL/PPO because gradients flow cleanly
                     through the residual stream without requiring LR warmup.
    4. Latent belief z_tau = FinalLN(h_N) in R^{d_model}
    5. Heads:
       - Actor:  mean = tanh(Linear(d_model -> act_dim))
                 log_std = clamp(learnable_param, -6.9, 0.0)
                 policy = Independent(Normal(mean, exp(log_std)), 1)
       - Critic: V(z_tau) = Linear(d_model -> 1)

Critical Detail: Causal + Episode-Boundary Attention Mask
---------------------------------------------------------
During chunked PPO training (and rolling-buffer inference), a length-K window
may span across an episode reset. If ``dones[b, m] == 1`` (meaning step ``m``
ended an episode and step ``m + 1`` started a fresh episode), then token ``i``
MUST NOT attend to token ``j`` whenever ``j <= m < i``. Otherwise, the policy
would leak velocity/position cues from a previous episode!
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Independent, Normal


def build_causal_episode_mask(
    dones: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    """Build a float additive attention mask enforcing causal + episode boundaries.

    Args:
        dones: Float or bool tensor of shape ``[B, K]`` where ``dones[b, m] == 1``
            means an episode ended *after* step ``m`` (so step ``m + 1`` begins
            a new episode).
        n_heads: Number of attention heads per Transformer layer.

    Returns:
        Float tensor of shape ``[B * n_heads, K, K]`` with:
            - ``0.0`` where query ``i`` is ALLOWED to attend to key ``j``
            - ``-inf`` where attention is BLOCKED (either ``j > i`` causally,
              or an episode reset occurred at some ``m`` with ``j <= m < i``).

    Mathematical Proof of No NaNs:
        For every query position ``i``, key ``j = i`` always satisfies ``j <= i``
        and ``episode_id[i] == episode_id[i]``, so the diagonal is always ``0.0``.
        Thus every row of softmax has at least one finite logit.
    """
    if dones.ndim != 2:
        raise ValueError(f"Expected dones of shape [B, K], got {tuple(dones.shape)}")

    batch_size, seq_len = dones.shape
    device = dones.device

    # Convert dones to integer boundary flags (0 or 1).
    # Shifting right by 1 means: episode_id increments at step (m + 1)
    # whenever step m had done == 1.
    done_int = (dones > 0.5).to(dtype=torch.long)
    shifted = torch.zeros_like(done_int)
    if seq_len > 1:
        shifted[:, 1:] = done_int[:, :-1]
    episode_ids = torch.cumsum(shifted, dim=1)  # [B, K]

    # Same-episode matrix: [B, K, K], entry (b, i, j) is True iff i and j
    # belong to the exact same episode segment within this window.
    same_episode = episode_ids.unsqueeze(2) == episode_ids.unsqueeze(1)

    # Lower-triangular causal mask: [1, K, K], entry (0, i, j) is True iff j <= i.
    causal = torch.tril(
        torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
    ).unsqueeze(0)

    allowed = causal & same_episode  # [B, K, K]

    # Additive float mask expected by nn.MultiheadAttention: 0.0 = attend, -inf = block.
    mask = torch.zeros(
        (batch_size, seq_len, seq_len), dtype=torch.float32, device=device
    )
    mask = mask.masked_fill(~allowed, float("-inf"))

    # Expand per head to [B * n_heads, K, K]
    return mask.repeat_interleave(n_heads, dim=0)


class GRUGatingLayer(nn.Module):
    """GTrXL GRU-style gating layer (Parisotto et al., ICML 2020).

    Replaces standard residual addition ``x + y`` with a learned GRU gate:
        r = sigmoid(W_r y + U_r x)
        z = sigmoid(W_z y + U_z x - b_g)
        h = tanh(W_g y + U_g (r * x))
        out = (1 - z) * x + z * h

    With ``gate_bias = +2.0``, ``z ~= sigmoid(-2) ~= 0.12`` at initialization,
    so every Transformer block starts close to an identity pass-through
    (``out ~= x``) and gradually opens its temporal memory as PPO trains.
    """

    def __init__(self, d_model: int, gate_bias: float = 2.0) -> None:
        super().__init__()
        self.w_r = nn.Linear(d_model, d_model, bias=False)
        self.u_r = nn.Linear(d_model, d_model, bias=False)
        self.w_z = nn.Linear(d_model, d_model, bias=False)
        self.u_z = nn.Linear(d_model, d_model, bias=False)
        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.u_g = nn.Linear(d_model, d_model, bias=False)
        self.gate_bias = nn.Parameter(torch.full((d_model,), float(gate_bias)))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r = torch.sigmoid(self.w_r(y) + self.u_r(x))
        z = torch.sigmoid(self.w_z(y) + self.u_z(x) - self.gate_bias)
        h = torch.tanh(self.w_g(y) + self.u_g(r * x))
        return (1.0 - z) * x + z * h


class PreLNTransformerBlock(nn.Module):
    """Single Pre-LayerNorm Causal Transformer block with optional GTrXL GRU gating."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: int = 2,
        gated: bool = True,
        gate_bias: float = 2.0,
    ) -> None:
        super().__init__()
        self.gated = bool(gated)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        hidden_dim = mlp_ratio * d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )
        if self.gated:
            self.gate_attn = GRUGatingLayer(d_model=d_model, gate_bias=gate_bias)
            self.gate_mlp = GRUGatingLayer(d_model=d_model, gate_bias=gate_bias)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply Pre-LN self-attention and Pre-LN feed-forward MLP.

        Args:
            x: Tensor of shape ``[B, K, d_model]``.
            attn_mask: Float mask of shape ``[B * n_heads, K, K]``.
            return_attn: If True, also return per-head attention weights
                of shape ``[B, n_heads, K, K]``.
        """
        h = self.ln1(x)
        attn_out, attn_weights = self.attn(
            h,
            h,
            h,
            attn_mask=attn_mask,
            need_weights=return_attn,
            average_attn_weights=False,
        )
        if self.gated:
            x = self.gate_attn(x, torch.relu(attn_out))
            x = self.gate_mlp(x, torch.relu(self.mlp(self.ln2(x))))
        else:
            x = x + attn_out
            x = x + self.mlp(self.ln2(x))
        return x, attn_weights


def _ortho_init(layer: nn.Linear, gain: float) -> None:
    """Orthogonal weight initialization with zero bias (standard for PPO)."""
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)


class TransformerActorCritic(nn.Module):
    """Pre-LN Causal Transformer Actor-Critic policy for POMDP navigation.

    Args:
        obs_dim: Dimension of partial observation vector ``o_t`` (default 18).
        act_dim: Dimension of continuous action vector ``a_t`` (default 2).
        ctx_len: Context window length ``K`` (default 16; can use 32).
        d_model: Transformer latent belief dimension (default 64; can use 128).
        n_layers: Number of Pre-LN Transformer blocks (default 2).
        n_heads: Number of attention heads per block (default 4).
        init_log_std: Initial value for learnable state-independent log_std.
    """

    LOG_STD_MIN: float = -2.5
    LOG_STD_MAX: float = 0.0

    def __init__(
        self,
        obs_dim: int = 18,
        act_dim: int = 2,
        ctx_len: int = 16,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        init_log_std: float = -0.5,
        gated: bool = True,
        gate_bias: float = 2.0,
        log_std_min: float = LOG_STD_MIN,
        log_std_max: float = LOG_STD_MAX,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )

        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.token_dim = self.obs_dim + self.act_dim + 1  # [o_t, a_{t-1}, r_{t-1}]
        self.ctx_len = int(ctx_len)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.gated = bool(gated)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        # Input projection + learned positional embeddings
        self.token_embed = nn.Linear(self.token_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, ctx_len, d_model) * 0.02)

        # Stack of Pre-LN Causal Transformer blocks (GTrXL GRU-gated by default)
        self.blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    gated=self.gated,
                    gate_bias=gate_bias,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(d_model)

        # Actor & Critic heads reading from latent belief z_t in R^{d_model}
        self.actor_mean = nn.Linear(d_model, act_dim)
        self.actor_log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        self.critic = nn.Linear(d_model, 1)

        # Clean PPO-friendly initialization for heads
        _ortho_init(self.token_embed, gain=1.0)
        _ortho_init(self.actor_mean, gain=0.01)
        _ortho_init(self.critic, gain=1.0)

    def encode(
        self,
        tokens: torch.Tensor,
        dones: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """Encode a batch of token sequences into latent belief states ``z``.

        Args:
            tokens: Shape ``[B, K, token_dim]`` where ``K <= self.ctx_len``.
            dones: Optional shape ``[B, K]`` episode-end flags. If None, uses
                pure causal masking (all zeros = single unbroken episode).
            return_attn: If True, returns a list of ``[B, n_heads, K, K]``
                attention tensors, one per Transformer layer.

        Returns:
            ``(z, attn_weights)`` where ``z`` has shape ``[B, K, d_model]``.
        """
        batch_size, seq_len, feat_dim = tokens.shape
        if feat_dim != self.token_dim:
            raise ValueError(
                f"Expected token_dim={self.token_dim}, got {feat_dim}"
            )
        if seq_len > self.ctx_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model ctx_len {self.ctx_len}"
            )

        if dones is None:
            dones = torch.zeros((batch_size, seq_len), device=tokens.device, dtype=torch.float32)

        attn_mask = build_causal_episode_mask(dones=dones, n_heads=self.n_heads)

        # Align positional embeddings cleanly (supports K == ctx_len and shorter K)
        x = self.token_embed(tokens) + self.pos_embed[:, :seq_len, :]

        attn_list: Optional[List[torch.Tensor]] = [] if return_attn else None
        for block in self.blocks:
            x, attn_w = block(x, attn_mask=attn_mask, return_attn=return_attn)
            if return_attn and attn_w is not None and attn_list is not None:
                attn_list.append(attn_w)

        z = self.final_ln(x)
        return z, attn_list

    def _dist_and_value_from_latent(
        self, z: torch.Tensor
    ) -> Tuple[Independent, torch.Tensor]:
        """Compute diagonal Gaussian policy distribution and value estimate from ``z``."""
        mean = torch.tanh(self.actor_mean(z))
        log_std = torch.clamp(self.actor_log_std, self.log_std_min, self.log_std_max)
        std = torch.exp(log_std).expand_as(mean)
        dist = Independent(Normal(mean, std), 1)
        values = self.critic(z).squeeze(-1)
        return dist, values

    def forward(
        self,
        tokens: torch.Tensor,
        dones: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[Independent, torch.Tensor, Optional[List[torch.Tensor]]]:
        """Run full sequence forward pass.

        Args:
            tokens: ``[B, K, token_dim]``
            dones:  ``[B, K]``
            return_attn: Whether to collect per-layer attention matrices.

        Returns:
            ``(dist, values, attn_weights)`` with ``values`` of shape ``[B, K]``.
        """
        z, attn_list = self.encode(tokens, dones=dones, return_attn=return_attn)
        dist, values = self._dist_and_value_from_latent(z)
        return dist, values, attn_list

    @torch.no_grad()
    def act(
        self,
        tokens: torch.Tensor,
        dones: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[List[torch.Tensor]]]:
        """Select action for the LATEST step in each sequence (reads ``z[:, -1, :]``).

        Args:
            tokens: Rolling context window ``[B, K, token_dim]``.
            dones: Rolling done flags ``[B, K]``.
            deterministic: If True, return the policy mean (for evaluation).
                If False, sample from the Gaussian policy (for exploration).
            return_attn: If True, also return attention weights for visualization.

        Returns:
            ``(action, log_prob, value, attn_weights)`` where:
                - ``action``:   ``[B, act_dim]``
                - ``log_prob``: ``[B]``
                - ``value``:    ``[B]``
        """
        z, attn_list = self.encode(tokens, dones=dones, return_attn=return_attn)
        z_last = z[:, -1, :]  # [B, d_model]
        dist, value = self._dist_and_value_from_latent(z_last)
        action = dist.mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, attn_list

    def evaluate_sequences(
        self,
        tokens: torch.Tensor,
        dones: torch.Tensor,
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parallel PPO evaluation across an entire batch of length-K chunks.

        Args:
            tokens:  ``[B, K, token_dim]``
            dones:   ``[B, K]``
            actions: ``[B, K, act_dim]`` (the raw sampled actions stored during rollout)

        Returns:
            ``(log_probs, entropy, values)``, each of shape ``[B, K]``.
        """
        dist, values, _ = self.forward(tokens, dones=dones, return_attn=False)
        log_probs = dist.log_prob(actions)  # [B, K]
        entropy = dist.entropy()            # [B, K]
        return log_probs, entropy, values
