"""Building blocks of BL3SS: STFT, gated convolutions, the DeFTAN block with its attention and
bidirectional-Mamba feed-forward, and the MLP head.

  paper term                              code
  --------------------------------------  ------------------------------------------------
  dual-branch gating (feature x gate)     GatedConv2d (patching), GatedConv (inside DeFTAN)
  factorized DeFTAN block                 DeFTANblock (T sub-block, then F sub-block)
  Cross DeFTAN                            DeFTANblock called with kv (cross-attention)
  F-Mamba-FFN / T-Mamba (ablation)        MambaFFN (bidirectional Mamba) in the F / T sub-block

Module attribute names (and the order in which modules are created) match the trained checkpoints.
"""
from functools import partial

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa
from einops import rearrange
from mamba_ssm.models.mixer_seq_simple import _init_weights
from mamba_ssm.modules.mamba2_simple import Mamba2Simple
from mamba_ssm.ops.triton.layer_norm import RMSNorm

# Attention numerics, set from the model config (`deterministic_attn`) by BL3SS.__init__:
# True -> fp32 attention with the MATH backend (reproducible); False -> bf16 attention.
DETERMINISTIC_ATTN = False


class STFT(nn.Module):
    def __init__(self, n_fft, n_hop, win_len):
        super().__init__()
        self.n_fft, self.n_hop, self.win_len = n_fft, n_hop, win_len
        self.register_buffer('window', torch.hann_window(win_len))

    def stft(self, x):
        """x: [..., N] waveform -> complex [..., F, T]."""
        shape = list(x.shape)
        X = torch.stft(x.reshape(-1, shape[-1]), n_fft=self.n_fft, hop_length=self.n_hop,
                       win_length=self.win_len, window=self.window, return_complex=True)
        return X.reshape(shape[:-1] + list(X.shape[-2:]))


class GatedConv2d(nn.Module):
    """2-D gated convolution: Conv1(x) (feature) x Mish(Conv2(x)) (gate)."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0):
        super().__init__()
        self.Conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.Conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.activation = nn.Mish()

    def forward(self, x):
        return self.Conv1(x) * self.activation(self.Conv2(x))


class GatedConv(nn.Module):
    """1-D gated convolution (kernel 3) along the sequence axis."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.Conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.Conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.Mish = nn.Mish()

    def forward(self, x):
        return self.Conv1(x) * self.Mish(self.Conv2(x))


class MLPLayer(nn.Module):
    """LayerNorm -> Linear -> GELU -> Linear."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(self.norm(x))))


class Attention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim * heads, bias=False)
        self.to_v = nn.Linear(dim, dim * heads, bias=False)
        self.to_k = nn.Linear(dim, dim * heads, bias=False)
        self.dropout = dropout
        self.to_out = nn.Sequential(nn.Linear(dim * heads, dim), nn.Dropout(dropout))

    def forward(self, q_in, kv_in):
        """q_in, kv_in: [B, L, dim]. Kept exactly as trained and evaluated in the paper:
        q/k/v reach SDPA as [B, L, heads, dim], so SDPA treats L as its batch-of-heads axis and
        attends over the `heads` axis at each position; and the attention dropout is applied in
        eval mode as well. In the Cross DeFTAN module this is how the features of the two ears are
        "adaptively combined at each time-frequency bin" (paper); the temporal and spectral context
        comes from the GatedConv and FFN / F-Mamba layers of DeFTANblock."""
        q = rearrange(self.to_q(q_in), 'b n (h d) -> b h n d', h=self.heads).transpose(1, 2).contiguous()
        k = rearrange(self.to_k(kv_in), 'b n (h d) -> b h n d', h=self.heads).transpose(1, 2).contiguous()
        v = rearrange(self.to_v(kv_in), 'b n (h d) -> b h n d', h=self.heads).transpose(1, 2).contiguous()
        if DETERMINISTIC_ATTN:
            backends = [SDPBackend.MATH]
        else:
            q, k, v = q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16)
            backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
        with sdpa_kernel(backends):
            out = sdpa(q, k, v, dropout_p=self.dropout)
        out = rearrange(out.transpose(1, 2), 'b h n d -> b n (h d)')
        return self.to_out(out.to(torch.float32))


class Block(nn.Module):
    """Pre-norm residual wrapper around a Mamba mixer.
    Adapted from mamba_ssm (Tri Dao, Albert Gu; Apache-2.0), non-fused path only."""
    def __init__(self, dim):
        super().__init__()
        self.norm = RMSNorm(dim, eps=1e-5)
        self.mixer = Mamba2Simple(dim, layer_idx=0, d_state=16, d_conv=4, expand=4, headdim=16)

    def forward(self, hidden_states, residual=None):
        residual = hidden_states + residual if residual is not None else hidden_states
        hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
        return self.mixer(hidden_states), residual


class BiMamba(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.forward_blocks = nn.ModuleList([Block(dim)])
        self.backward_blocks = nn.ModuleList([Block(dim)])
        self.apply(partial(_init_weights, n_layer=1))
        self.FC = nn.Linear(2 * dim, 2 * dim)

    @staticmethod
    def _run(blocks, x):
        residual = None
        for block in blocks:
            x, residual = block(x, residual)
        return x + residual

    def forward(self, x):
        fwd = self._run(self.forward_blocks, x.clone())
        bwd = torch.flip(self._run(self.backward_blocks, torch.flip(x, [1])), [1])
        return self.FC(torch.cat([fwd, bwd], -1))


class MambaFFN(nn.Module):
    """Mamba-FFN: bidirectional Mamba along the sub-block's sequence axis (F-Mamba-FFN in the F
    sub-block). `hidden_dim` is unused; it keeps the signature of FeedForward."""
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(BiMamba(dim), nn.Mish(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(2 * dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.Mish(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, kv=None):
        if kv is None:
            return self.fn(self.norm(x))
        return self.fn(self.norm(x), self.norm(kv))       # cross-attention: one shared LayerNorm


class LayerNormalization4D(nn.Module):
    """LayerNorm over the channel axis of [B, C, F, T]."""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, unbiased=False, keepdim=True) + self.eps)
        return (x - mu) / std * self.gamma + self.beta


class DeFTANblock(nn.Module):
    """Factorized DeFTAN block (paper: "factorized DeFTAN blocks decouple temporal and spectral
    dynamics"). Two sub-blocks on a [B, C, F, T] map: the first runs along T (one sequence per
    frequency), the second along F (one sequence per frame). Each is GatedConv -> attention -> FFN,
    with residuals. With `kv` given it is the paper's Cross DeFTAN: queries from q, keys/values
    from kv (Q_L with K_R, V_R for z_{L->R}).

    mamba_axis: 'freq' -> bidirectional-Mamba FFN in the F sub-block, linear FFN in the T sub-block
                (F-Mamba, the BL3SS default); 'time' -> the reverse (T-Mamba ablation).
    """
    def __init__(self, dim, hidden_dim, n_head, dropout, eps, mamba_axis='freq'):
        super().__init__()
        ffn_t = MambaFFN if mamba_axis == 'time' else FeedForward
        ffn_f = MambaFFN if mamba_axis == 'freq' else FeedForward
        self.intra_norm = LayerNormalization4D(dim, eps)
        self.intra_inv = GatedConv(dim, dim)
        self.intra_att = PreNorm(dim, Attention(dim, n_head, dropout))
        self.intra_ffw = PreNorm(dim, ffn_t(dim, hidden_dim, dropout))
        self.inter_norm = LayerNormalization4D(dim, eps)
        self.inter_inv = GatedConv(dim, dim)
        self.inter_att = PreNorm(dim, Attention(dim, n_head, dropout))
        self.inter_ffw = PreNorm(dim, ffn_f(dim, hidden_dim, dropout))

    def forward(self, q, kv=None):
        """q, kv: [B, C, F, T] -> [B, C, F, T]."""
        if kv is None:
            kv = q
        B, C, F, T = q.shape

        # sub-block 1: sequences along T
        q_t = self.intra_norm(q).transpose(1, 2).contiguous().view(B * F, C, T)
        q_t = self.intra_inv(q_t) + q_t
        kv_t = self.intra_norm(kv).transpose(1, 2).contiguous().view(B * F, C, T)
        kv_t = self.intra_inv(kv_t) + kv_t
        q_t, kv_t = q_t.transpose(1, 2), kv_t.transpose(1, 2)               # [BF, T, C]
        q_t = self.intra_att(q_t, kv=kv_t) + q_t
        q_t = self.intra_ffw(q_t) + q_t
        q_t = q_t.transpose(1, 2).view(B, F, C, T).transpose(1, 2).contiguous() + q

        # sub-block 2: sequences along F (keys/values from the original kv)
        q_f = self.inter_norm(q_t).permute(0, 3, 1, 2).contiguous().view(B * T, C, F)
        q_f = self.inter_inv(q_f) + q_f
        kv_f = self.inter_norm(kv).permute(0, 3, 1, 2).contiguous().view(B * T, C, F)
        kv_f = self.inter_inv(kv_f) + kv_f
        q_f, kv_f = q_f.transpose(1, 2), kv_f.transpose(1, 2)               # [BT, F, C]
        q_f = self.inter_att(q_f, kv=kv_f) + q_f
        q_f = self.inter_ffw(q_f) + q_f
        return q_f.transpose(1, 2).view(B, T, C, F).permute(0, 2, 3, 1).contiguous() + q_t
