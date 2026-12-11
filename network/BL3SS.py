"""BL3SS (paper: "Our Approach", Fig. 2).

  paper                                          code
  ---------------------------------------------  ----------------------------------------------
  complex spectrogram input x_{L,R}              BL3SS.forward (real/imag stacked per ear)
  monaural encoder (weight-shared, per ear)      MonauralEncoder = PatchEmbed + DeFTAN blocks
  interaural fusion encoder                      InterauralModule (Cross DeFTAN + gate + DeFTAN)
  object splitter (object-centric expansion)     InterauralModule.upsample (n_sources > 1)
  CRNN localization head (DOA p_hat_j(t),        DOANet.conv / feat_proj / gru / mlp_doa /
    distance d_hat_j(t))                           distance_mlp
  CRNN activity-detection head (a_hat_j(t))      DOANet.onoff_* (n_sources > 1)
  PIT pairing (with slot-1 anchoring for S = 1)  BL3SS.assign_slots
  L_total, L_DOA, L_dist, L_det, Eqs. (2)-(5)    BL3SS.loss -> keys 'total', 'doa', 'dist', 'det'

Module attribute names (e.g. `upsample`, `integration_head`, `onoff_*`) are those of the trained
checkpoints, so they are kept although the paper names the parts differently.

Single source (n_sources = 1; Table 1): the object splitter is removed and the features are averaged
over time before the task MLPs, giving one DOA vector and one distance class per clip.
Multi source (n_sources = S = S_max > 1; Table 2): S object slots, each with a per-frame DOA,
distance class and activity logit. Slots are matched to sources once per clip and every loss is then
computed per frame under that matching.

Encoder ablations of Table 1 (Treble10, single source), see configs/ablation/:
  per-ear enc. -> LR-stack           `lr_stack: true`
  F-Mamba -> T-Mamba                 `mono_encoder.mamba_axis: time`
  cross-attn -> subtraction          `interaural_fusion: subtraction`
  complex -> log-magnitude           `spectrogram_input: logmag`
"""
import itertools

import torch
from torch import nn
import torch.nn.functional as F

from network import modules
from network.modules import STFT, GatedConv2d, DeFTANblock, MLPLayer


def angular_loss(x, y):
    """Mean of D_ang(x, y) = arccos(x . y) (rad) over rows of [..., 3], after L2 normalization:
    the summand of L_DOA, Eq. (3). The cosine is clamped to +-0.999 to keep the gradient finite."""
    x = x / (torch.linalg.norm(x, dim=-1, keepdim=True) + 1e-8)
    y = y / (torch.linalg.norm(y, dim=-1, keepdim=True) + 1e-8)
    return torch.acos(torch.clamp((x * y).sum(-1), -0.999, 0.999)).mean()


class BL3SS(nn.Module):
    def __init__(self, conf):
        super().__init__()
        modules.DETERMINISTIC_ATTN = conf['deterministic_attn']
        self.n_sources = conf['n_sources']
        self.logmag = conf['spectrogram_input'] == 'logmag'
        self.lr_stack = conf['lr_stack']
        self.stft = STFT(conf['n_fft'], conf['n_hop'], conf['win_len'])
        if self.lr_stack:
            self.stack_encoder = PatchEmbed(conf, in_channels=4)
        else:
            self.monaural_encoder = MonauralEncoder(conf)
        self.interaural_module = InterauralModule(conf)
        self.mlp_doa = DOANet(conf)
        self.register_buffer('dist_centers', torch.tensor(conf['dist_centers'], dtype=torch.float32))

    def forward(self, wave):
        """wave: [B, 2, N] binaural waveform.
        Returns (doa, dist_logits, onoff_logits):
          n_sources = 1: [B, 3], [B, D], None
          n_sources = S: [B, S, T, 3], [B, S, T, D], [B, S, T]  (T = STFT frames / patch stride)
        """
        # "Lossless complex-domain representation": STFT (640-sample window, 320 hop, 640-point FFT)
        x = self.stft.stft(wave)                                            # [B, 2, F, T] complex
        B, _, Fq, T = x.shape
        if self.logmag:                                                     # ablation: complex -> log-magnitude
            x = 20.0 * torch.log10(x.abs().pow(2).clamp(min=1e-10))        # [B, 2, F, T]
            x_l, x_r = x[:, 0:1], x[:, 1:2]
        else:
            x = torch.view_as_real(x.permute(0, 2, 3, 1)).reshape(B, Fq, T, -1).permute(0, 3, 1, 2).contiguous()
            x_l, x_r = x[:, :2], x[:, 2:]                                   # x_L, x_R in R^{2 x F x T}

        if self.lr_stack:
            x_l = x_r = self.stack_encoder(torch.cat([x_l, x_r], dim=1))
        else:
            x_l = self.monaural_encoder(x_l)                                # z_L (shared weights)
            x_r = self.monaural_encoder(x_r)                                # z_R
        x = self.interaural_module(x_l, x_r)                                # [B*S, C, N_F, N_T], object maps z_j
        doa, dist_logits, onoff_logits = self.mlp_doa(x, per_frame=self.n_sources > 1)
        if self.n_sources > 1:
            S, Tm = self.n_sources, doa.shape[1]
            doa = doa.view(-1, S, Tm, doa.shape[-1])
            dist_logits = dist_logits.view(-1, S, Tm, dist_logits.shape[-1])
            onoff_logits = onoff_logits.view(-1, S, Tm)
        return doa, dist_logits, onoff_logits

    def distance_class(self, y_doa):
        """Ground-truth distance class (the one-hot d_j(t) of L_dist, Eq. (4)): the nearest of the D = 5
        `dist_centers` (0.5-2.5 m) to the true distance ||y_doa|| (m)."""
        d = torch.norm(y_doa, dim=-1)
        return torch.argmin(torch.abs(d.unsqueeze(-1) - self.dist_centers), dim=-1)

    def assign_slots(self, doa_static, y_doa):
        """Clip-level slot-to-source matching (paper: "Pairing ground-truth and prediction during
        training"; at test time the "clip-level permutation-invariant slot-to-source alignment").
        doa_static [B, S, 3] (time-mean slot DOA), y_doa [B, S, 3] (absent sources = zero vectors).
        Returns best_perm [B, S]: ground-truth source j -> slot.
        PIT: the permutation with the smallest mean angular distance D_ang over the present sources,
        i.e. the DOA loss of Eq. (3) as pairing score. Anchoring: a clip with a single source always
        uses slot 0 (the paper's first object slot, j = 1). evaluate.py uses the same rule."""
        B, S, _ = doa_static.shape
        dev = doa_static.device
        present = (y_doa.norm(dim=-1) > 1e-6).float()                       # [B, S]
        p = doa_static / (doa_static.norm(dim=-1, keepdim=True) + 1e-8)
        g = y_doa / (y_doa.norm(dim=-1, keepdim=True) + 1e-8)
        ang = torch.acos(torch.clamp(torch.einsum('bic,bjc->bij', p, g), -0.999, 0.999))  # [B, slot, gt]
        perms = list(itertools.permutations(range(S)))
        arange_s = torch.arange(S, device=dev)
        costs = torch.stack([(ang[:, torch.tensor(perm, device=dev), arange_s] * present).sum(1)
                             / (present.sum(1) + 1e-8) for perm in perms], dim=1)  # [B, S!]
        best_perm = torch.tensor(perms, device=dev)[costs.argmin(dim=1)]     # [B, S]

        single = present.sum(1) == 1
        if bool(single.any()):
            j0 = present.argmax(1)                                           # the active gt source
            cols = torch.arange(S, device=dev).unsqueeze(0).expand(B, S)
            is_j0 = cols == j0.unsqueeze(1)
            others = (~is_j0).long()
            forced = torch.where(is_j0, torch.zeros_like(cols), others.cumsum(1) - others + 1)
            best_perm = torch.where(single.unsqueeze(1), forced, best_perm)
        return best_perm

    def loss(self, outputs, y_doa, onoff_gt=None):
        """Training objective, paper "Training Objectives":
          L_total = L_DOA + L_dist + L_det                                   Eq. (2)
          L_DOA   mean of D_ang over ground-truth-active (j, t)              Eq. (3)
          L_dist  mean cross-entropy over ground-truth-active (j, t)         Eq. (4)
          L_det   binary cross-entropy averaged over all S_max x T_m         Eq. (5)
        Single source: one clip-level prediction and no activity head, so L_total = L_DOA + L_dist.
        y_doa: [B, S, 3] source positions (zeros for absent sources); onoff_gt: ground-truth activity
        a_j(t), [B, S, T_stft]."""
        doa, dist_logits, onoff_logits = outputs
        if self.n_sources == 1:
            y = y_doa.squeeze(1)
            losses = {'doa': angular_loss(doa, y),
                      'dist': F.cross_entropy(dist_logits, self.distance_class(y))}
            losses['total'] = losses['doa'] + losses['dist']
            return losses

        B, S, Tm, _ = doa.shape
        if onoff_gt.shape[-1] != Tm:                                         # labels -> model frame grid
            onoff_gt = F.interpolate(onoff_gt.float(), size=Tm, mode='nearest')
        best_perm = self.assign_slots(doa.mean(dim=2), y_doa)
        active = (onoff_gt > 0.5) & (y_doa.norm(dim=-1) > 1e-6).unsqueeze(-1)   # a_j(t), [B, S, T] gt order

        def aligned(t):                                                      # slot outputs in gt order
            return torch.gather(t, 1, best_perm.view(B, S, 1, 1).expand(B, S, Tm, t.shape[-1]))

        if bool(active.any()):
            tgt = y_doa.unsqueeze(2).expand(B, S, Tm, 3)
            dist_tgt = self.distance_class(y_doa).unsqueeze(2).expand(B, S, Tm)
            loss_doa = angular_loss(aligned(doa)[active], tgt[active])                  # L_DOA, Eq. (3)
            loss_dist = F.cross_entropy(aligned(dist_logits)[active], dist_tgt[active])  # L_dist, Eq. (4)
        else:
            loss_doa, loss_dist = doa.sum() * 0.0, dist_logits.sum() * 0.0
        # activity target per slot: a_j(t) of the source matched to that slot, 0 for unmatched slots
        onoff_tgt = torch.zeros_like(onoff_logits).scatter_(1, best_perm.view(B, S, 1).expand(B, S, Tm),
                                                            onoff_gt.float())
        loss_det = F.binary_cross_entropy_with_logits(onoff_logits, onoff_tgt)          # L_det, Eq. (5)
        return {'doa': loss_doa, 'dist': loss_dist, 'det': loss_det,
                'total': loss_doa + loss_dist + loss_det}                               # L_total, Eq. (2)


class PatchEmbed(nn.Module):
    """Gated Convolutional Encoder (paper: "Monaural cue encoding by spectral sequence modeling"):
    1x1 conv -> GELU -> gated 2-D conv (feature x gate) with stride = kernel = patch_size (3, 3),
    i.e. patching the spectrogram with a stride of 3 in frequency and time -> GroupNorm."""
    def __init__(self, conf, in_channels):
        super().__init__()
        dim = conf['dim']
        self.stride = tuple(conf['patch_size'])
        self.patch_conv = nn.Sequential(
            nn.Conv2d(in_channels, dim // 2, kernel_size=1, bias=False),
            nn.GELU(),
            GatedConv2d(dim // 2, dim, kernel_size=self.stride, stride=self.stride),
            nn.GroupNorm(1, dim, eps=conf['eps']),
        )

    def forward(self, x):
        pad_f = -x.shape[2] % self.stride[0]
        pad_t = -x.shape[3] % self.stride[1]
        if pad_f or pad_t:
            x = F.pad(x, (0, pad_t, 0, pad_f))
        return self.patch_conv(x)


class MonauralEncoder(PatchEmbed):
    """Monaural encoder (weight-shared, applied to each ear): Gated Convolutional Encoder -> factorized
    DeFTAN blocks with F-Mamba-FFN. Output z_L or z_R in R^{C x N_F x N_T}."""
    def __init__(self, conf):
        super().__init__(conf, in_channels=1 if conf['spectrogram_input'] == 'logmag' else 2)
        c = conf['mono_encoder']
        self.blocks = nn.ModuleList([
            DeFTANblock(conf['dim'], conf['dim'] * c['dim_ratio'], c['n_head'], c['dropout'], conf['eps'],
                        mamba_axis=c['mamba_axis'])
            for _ in range(c['n_layers'])])

    def forward(self, x):
        x = super().forward(x)
        for block in self.blocks:
            x = block(x)
        return x


class InterauralModule(nn.Module):
    """Interaural fusion encoder (paper: "Dynamic interaural modeling using cross-attention and gated
    fusion") followed, for S > 1, by the object splitter (paper: "Object-centric feature
    expansion for multi-source scenes").
    interaural_fusion: 'cross_attn'  -> Cross DeFTAN (`cross_attn`, one block shared by both
                                        directions), sigmoid gate (`integration_head`), Eq. (1);
                       'subtraction' -> z_L - z_R (ablation "cross-attn -> subtraction").
    With lr_stack (ablation "per-ear enc. -> LR-stack") the stacked stream is used as is.
    The fused map is refined by the final DeFTAN block(s) (`blocks`)."""
    def __init__(self, conf):
        super().__init__()
        c = conf['interaural_encoder']
        dim = conf['dim']
        self.n_sources = conf['n_sources']
        self.fusion = 'stack' if conf['lr_stack'] else conf['interaural_fusion']
        if self.fusion == 'cross_attn':
            self.cross_attn = DeFTANblock(dim, c['dim_ratio'] * dim, c['n_head'], c['dropout'], conf['eps'])
            self.integration_head = nn.Sequential(nn.Conv2d(dim * 2, dim, kernel_size=1), nn.Sigmoid())
        self.blocks = nn.ModuleList([
            DeFTANblock(dim, dim * c['dim_ratio'], c['n_head'], c['dropout'], conf['eps'])
            for _ in range(c['n_layers'])])
        if self.n_sources > 1:                                               # object splitter: C -> S_max * C
            self.upsample = nn.Sequential(
                nn.Conv2d(dim, dim * self.n_sources, kernel_size=3, padding=1),
                nn.Mish(inplace=True),
                nn.GroupNorm(1, dim * self.n_sources),
            )

    def forward(self, x_l, x_r):
        if self.fusion == 'cross_attn':
            # z_{L->R}: queries from z_L, keys/values from z_R. The reciprocal pass then takes its
            # queries from z_R and its keys/values from z_{L->R} (the updated x_l).
            x_l = self.cross_attn(x_l, x_r)                                  # z_{L->R}
            x_r = self.cross_attn(x_r, x_l)                                  # z_{R->L}
            gate = self.integration_head(torch.cat([x_l, x_r], dim=1))       # sigma
            x = x_l * gate + x_r * (1 - gate)                                # z_inter, Eq. (1)
        elif self.fusion == 'subtraction':
            x = x_l - x_r
        else:                                                                # lr_stack: x_l is x_r
            x = x_l
        for block in self.blocks:
            x = block(x)
        if self.n_sources > 1:                                               # split into S_max maps z_j
            B, C, Fq, T = x.shape
            x = self.upsample(x).view(B, self.n_sources, C, Fq, T).reshape(-1, C, Fq, T)
        return x


def _freq_conv(dim, nested):
    """(3x3 conv, BN, GELU, max-pool over frequency by 2, dropout) x 3: F -> F / 8.
    `nested` only sets the module layout (= checkpoint key names) of the two trained heads."""
    layers = [[nn.Conv2d(dim, dim, 3, 1, 1), nn.BatchNorm2d(dim), nn.GELU(), nn.MaxPool2d((2, 1)),
               nn.Dropout(0.1)] for _ in range(3)]
    if nested:
        return nn.Sequential(*[nn.Sequential(*layer) for layer in layers])
    return nn.Sequential(*[m for layer in layers for m in layer])


class DOANet(nn.Module):
    """Task heads (paper: "Joint 3D localization and source activity detection via task heads";
    details in Supplement A), applied to each object map z_j:
      CRNN localization head: frequency-collapsing conv -> linear -> 2-layer BiGRU over time ->
        `mlp_doa` (3-D DOA p_hat_j(t), unnormalized; normalized in the loss and metrics) and
        `distance_mlp` (D-class distance logits for d_hat_j(t)).
      CRNN activity-detection head (multi source only): `onoff_conv` -> `onoff_proj` -> `onoff_gru`
        -> `onoff_lin` (activity logit; sigmoid = a_hat_j(t)).
    Single source: the GRU output is averaged over time, giving one prediction per clip."""
    def __init__(self, conf):
        super().__init__()
        dim, hid = conf['dim'], 2 * conf['dim']
        n_freq_patches = -(-(conf['n_fft'] // 2 + 1) // conf['patch_size'][0])   # ceil
        f_pooled = n_freq_patches // 8
        self.conv = _freq_conv(dim, nested=True)
        self.feat_proj = nn.Linear(dim * f_pooled, hid)
        self.gru = nn.GRU(hid, hid, num_layers=2, batch_first=True, bidirectional=True)
        self.mlp_doa = MLPLayer(2 * hid, conf['proj_dim'], 3)
        if conf['n_sources'] > 1:
            self.onoff_conv = _freq_conv(dim, nested=False)
            self.onoff_proj = nn.Linear(dim * f_pooled, hid)
            self.onoff_gru = nn.GRU(hid, hid, num_layers=2, batch_first=True, bidirectional=True)
            self.onoff_lin = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU(), nn.Linear(hid, 1))
            # Not used by any output or loss; kept so the trained 3-source checkpoint loads strictly
            # and the seeded initialization of the layers after it is unchanged.
            self.presence_mlp = nn.Sequential(nn.Linear(2 * hid, conf['proj_dim']), nn.GELU(),
                                              nn.Linear(conf['proj_dim'], 1))
        self.distance_mlp = nn.Sequential(nn.Linear(2 * hid, conf['proj_dim']), nn.GELU(),
                                          nn.Linear(conf['proj_dim'], len(conf['dist_centers'])))

    @staticmethod
    def _to_sequence(x):                                                     # [B, C, F, T] -> [B, T, C*F]
        B, C, Fq, T = x.shape
        return x.permute(0, 3, 1, 2).reshape(B, T, C * Fq)

    def forward(self, x, per_frame):
        onoff = None
        if per_frame:
            h, _ = self.onoff_gru(self.onoff_proj(self._to_sequence(self.onoff_conv(x))))
            onoff = self.onoff_lin(h).squeeze(-1)                            # [B*S, T]
        x, _ = self.gru(self.feat_proj(self._to_sequence(self.conv(x))))    # [B*S, T, 2*hid]
        if not per_frame:
            x = x.mean(dim=1)                                                # one prediction per clip
        return self.mlp_doa(x), self.distance_mlp(x), onoff
