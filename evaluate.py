"""Test-set evaluation: the metrics of Tables 1 and 2 of the paper.

Paper references are by name, because the paper has no section numbers ("Metrics" is the subsection
Results > Metrics). Equation and table numbers are those of the camera-ready paper.

Conventions: directions are unit vectors p = (p_x, p_y, p_z) in the head frame, with x = front,
y = left (the interaural axis) and z = up. p_hat is the prediction and p the reference (ground truth).
Azimuth is atan2(p_y, p_x) and elevation arcsin(p_z). Angles are in degrees.

Metric keys (printed in the column order of the paper tables):

  key      paper term [symbol]                          paper location
  -------  -------------------------------------------  -------------------------------------------
  AD       angular distance [AD]                        Metrics; Tables 1-3
  ΔAz      azimuth error [ΔAz]                          Metrics; Tables 1-2; Fig. 3 (left)
  ΔEl      elevation error [ΔEl]                        Metrics; Tables 1-2; Fig. 3 (right)
  ER20     error rate [ER_20], %                        Metrics; Tables 1-3
  FBC      front-back confusion rate [FBC], %           Metrics; Tables 1-2
  Δφ_y     cone-of-confusion deviation [Δφ_y]           Metrics > Geometric-Ambiguity-Excluded
                                                        Metrics, Eq. (6); Tables 1-2
  ΔAz_PIT  front-back permutation-invariant azimuth     Metrics > Geometric-Ambiguity-Excluded
           error [ΔAz_PIT]                              Metrics, Eq. (7); Tables 1-2; Fig. 3 (left)
  Dist.    distance classification accuracy             Metrics; Tables 1-2
           [Dist. Acc, "Dist." in the tables], %
  RDE      relative distance error [RDE], ratio         Metrics; Tables 1-2
  LR       frame-level localization recall [LR], %      Metrics; Table 2 (multi-source only)
  F1       frame-level F1 score [F1], %                 Metrics; Table 2 (multi-source only)

Definitions (direction_errors, distance_errors, matched_pair_rde, evaluate_multisrc):
  AD       D_ang(p_hat, p) = arccos(p_hat . p), the great-circle angle of the DOA loss, Eq. (3).
  ΔAz      wrapped absolute azimuth difference, d_az(p_hat, p).
  ΔEl      |elevation(p_hat) - elevation(p)|.
  ER20     share of estimates with AD > 20°.
  FBC      the FBC rate of Fischer et al. (2020), extended from the horizontal plane to 3-D: the share
           of estimates in the incorrect front-back hemisphere, sign(p_hat_x) * sign(p_x) < 0. This is the quantity reported in Tables 1 and 2 (e.g.
           Treble10, single source, BL3SS: 4.03). Fischer's weighted FBC score is not computed.
  Δφ_y     Eq. (6): |φ_y(p_hat) - φ_y(p)| with φ_y(p) = arcsin(p_y), the angle that selects the
           cone of confusion. Insensitive to the front-back and up-down position on that cone.
  ΔAz_PIT  Eq. (7) with the front-back mirror M(p) = (-p_x, p_y, p_z): the azimuth error d_az
           against whichever of p and M(p) is angularly closer to p_hat (p on ties). Since
           p_hat . M(p) - p_hat . p = -2 p_hat_x p_x, M(p) is chosen exactly when p_hat and p lie in
           different front-back hemispheres, which is also exactly when d_az(p_hat, M(p)) <
           d_az(p_hat, p). The value therefore equals min{d_az(p_hat, p), d_az(p_hat, M(p))} of
           Eq. (7), up to float32 rounding for directions near the poles.
  Dist.    5-class accuracy: argmax of the distance logits against the class whose centre
           (`dist_centers` = 0.5, 1.0, ..., 2.5 m) is nearest to the true distance r = ||y_doa||.
  RDE      |r_hat - r| / r (DCASE 2025 Task 3 definition), with r_hat = sum_c P(c) * centre_c,
           the probability-weighted mean of the class centres.
  LR       TP / (TP + FN); F1 = 2 TP / (2 TP + FP + FN). Detection uses threshold 0.5 on the sigmoid
           activity outputs a_hat_j(t) of the aligned slots against the ground-truth activity
           a_j(t), counted over all slots and frames.

Protocols:
  Single source (n_sources = 1; Table 1, "Static Single-Source Localization"): one DOA and distance
  prediction per clip. Every metric is a mean over the `test_len` (18,887) Treble10 test clips.

  Multi source (n_sources = S > 1; Table 2, "Object-Centric Multi-Source Localization"): a separate
  row for each source count k = 1, 2, 3, with `test_len` scenes each. The paper's "clip-level
  permutation-invariant slot-to-source alignment" is BL3SS.assign_slots on the time-averaged slot
  DOAs, the same rule as in training. In both training and evaluation it puts a clip with a single
  source on slot 0, and the k = 1 row of Table 2 was computed this way.
  AD to Dist. are averaged over all (source, frame) pairs whose ground-truth activity a_j(t) is 1,
  irrespective of the predicted activity (paper: "computed on ground-truth-active frames").
  RDE uses its own pairing ("matched source pairs", the DCASE 2025 Task 3 procedure; see
  matched_pair_rde).
"""
import itertools
import math
import time
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset_multisrc import MultiSrcOnTheFlyDataset

DEG = 180.0 / math.pi
PERCENT = ('ER20', 'FBC', 'Dist.')           # reported in %; RDE is a ratio, the rest in degrees


def _az_el(u):
    return torch.atan2(u[..., 1], u[..., 0]), torch.asin(u[..., 2].clamp(-1.0, 1.0))


def _wrapped(delta):
    return torch.atan2(torch.sin(delta), torch.cos(delta)).abs()


def direction_errors(pred, true):
    """pred, true: [..., 3] -> per-estimate AD, ΔAz, ΔEl, ER20, FBC, Δφ_y, ΔAz_PIT (module docstring).
    ER20 and FBC are booleans; their means are the reported rates."""
    p, t = F.normalize(pred, dim=-1), F.normalize(true, dim=-1)
    cos = (p * t).sum(-1).clamp(-1.0, 1.0)
    ad = torch.acos(cos) * DEG                                              # AD = D_ang(p_hat, p)
    az_p, el_p = _az_el(p)
    az_t, el_t = _az_el(t)
    t_mirror = t.clone()                                                    # M(p) = (-p_x, p_y, p_z)
    t_mirror[..., 0] = -t_mirror[..., 0]
    use_mirror = (p * t_mirror).sum(-1).clamp(-1.0, 1.0) > cos              # M(p) angularly closer
    az_pit = torch.where(use_mirror, _az_el(t_mirror)[0], az_t)
    return {
        'AD': ad,
        'ΔAz': _wrapped(az_p - az_t) * DEG,
        'ΔEl': (el_p - el_t).abs() * DEG,
        'ER20': ad > 20.0,
        'FBC': (torch.sign(p[..., 0]) * torch.sign(t[..., 0])) < 0,          # incorrect front-back hemisphere
        'Δφ_y': (torch.asin(p[..., 1].clamp(-1.0, 1.0))                      # Eq. (6)
                 - torch.asin(t[..., 1].clamp(-1.0, 1.0))).abs() * DEG,
        'ΔAz_PIT': _wrapped(az_p - az_pit) * DEG,                            # Eq. (7), see docstring
    }


def expected_distance(dist_prob, centers):
    """r_hat = sum_c P(c) * centre_c, the probability-weighted mean of the distance-class centres."""
    return (dist_prob * centers).sum(-1)


def distance_errors(dist_logits, y_doa, net):
    """Dist. (correct-class indicator) and RDE of one distance prediction per row.
    dist_logits [..., D]; y_doa [..., 3], whose norm is the true distance r (m)."""
    r = y_doa.norm(dim=-1)
    r_hat = expected_distance(torch.softmax(dist_logits.float(), dim=-1), net.dist_centers)
    return {'Dist.': dist_logits.argmax(-1) == net.distance_class(y_doa),
            'RDE': (r_hat - r).abs() / r.clamp_min(1e-6)}


def matched_pair_rde(doa, onoff_logits, dist_logits, y_doa, active, centers, block=5, threshold=0.5):
    """Multi-source RDE over matched source pairs, following DCASE 2025 Task 3.
    Returns (sum of RDE, number of matched pairs).

    The model frames (60 ms: 20 ms STFT hop x time patch stride 3) are averaged in blocks of `block`;
    trailing frames that do not fill a block are dropped. Per block:
      slot DOA        mean unit vector, renormalized
      slot activity   mean sigmoid probability > threshold
      slot r_hat      from the mean distance-class probabilities
      source active   ground-truth active in at least half of the block's frames
    Slots are paired with sources by the permutation of the minimum total cost: the angular
    distance for (active slot, active source), 360 for exactly one of them active, and 0 for neither.
    A matched pair is a slot-source pair of this permutation in which both are active; RDE is
    averaged over all matched pairs, without a threshold.

    The slot order is the model's raw order, so this pairing is independent of the clip-level
    alignment used by the other metrics.
    doa [B, S, T, 3], onoff_logits [B, S, T], dist_logits [B, S, T, D] (raw slot order);
    y_doa [B, S, 3] (zeros = absent source); active [B, S, T] bool (ground-truth order).
    """
    def pool(x):                                                            # [B, S, T, ...] -> [B, S, T // block, ...]
        n = x.shape[2] // block
        return x[:, :, :n * block].reshape(*x.shape[:2], n, block, *x.shape[3:]).mean(3)

    pred = F.normalize(pool(F.normalize(doa, dim=-1)), dim=-1)                       # [B, S, Tb, 3]
    pred_active = pool(torch.sigmoid(onoff_logits)) > threshold                       # [B, S, Tb]
    r_hat = expected_distance(pool(torch.softmax(dist_logits.float(), dim=-1)), centers)
    src_active = pool(active.float()) >= 0.5                                          # [B, S, Tb]
    r = y_doa.norm(dim=-1)                                                            # [B, S]
    ang = torch.acos(torch.einsum('bstc,bjc->bsjt', pred, F.normalize(y_doa, dim=-1)).clamp(-1, 1)) * DEG
    both = pred_active.unsqueeze(2) & src_active.unsqueeze(1)                         # [B, slot, src, Tb]
    one = pred_active.unsqueeze(2) ^ src_active.unsqueeze(1)
    cost = torch.where(both, ang, torch.where(one, torch.full_like(ang, 360.0), torch.zeros_like(ang)))
    S = doa.shape[1]
    perms = list(itertools.permutations(range(S)))
    total = torch.stack([sum(cost[:, s, j] for s, j in enumerate(perm)) for perm in perms], -1)  # [B, Tb, S!]
    slot_to_src = torch.tensor(perms, device=doa.device)[total.argmin(-1)]           # [B, Tb, S]
    matched = torch.gather(both.permute(0, 3, 1, 2), 3, slot_to_src.unsqueeze(-1)).squeeze(-1)
    r_pair = torch.gather(r.unsqueeze(1).expand(-1, slot_to_src.shape[1], -1), 2, slot_to_src)
    rde = (r_hat.permute(0, 2, 1) - r_pair).abs() / r_pair.clamp_min(1e-6)            # [B, Tb, S]
    return float(rde[matched].sum().item()), int(matched.sum().item())


class MeanOverMask:
    def __init__(self):
        self.sums, self.n = {}, 0

    def add(self, values, mask):
        for k, v in values.items():
            self.sums[k] = self.sums.get(k, 0.0) + float(v[mask].sum().item())
        self.n += int(mask.sum().item())

    def result(self):
        return {k: (100.0 if k in PERCENT else 1.0) * s / max(self.n, 1) for k, s in self.sums.items()}


def _loader(conf):
    return DataLoader(MultiSrcOnTheFlyDataset(conf, 'test'), batch_size=conf['batch_size'], shuffle=False,
                      num_workers=conf['num_workers'])


@torch.inference_mode()
def evaluate_single(conf, net, device):
    """Table 1 protocol: one prediction per clip, every metric averaged over clips."""
    acc = MeanOverMask()
    for wave, y_doa in _loader(conf):
        wave, y = wave.to(device), y_doa.to(device).squeeze(1)              # [B, 3]
        doa, dist_logits, _ = net(wave)
        errs = direction_errors(doa, y) | distance_errors(dist_logits, y, net)
        acc.add(errs, torch.ones_like(errs['AD'], dtype=torch.bool))
    return acc.result()


@torch.inference_mode()
def evaluate_multisrc(conf, net, device, k):
    """Table 2 protocol for scenes with exactly k sources (module docstring)."""
    conf = dict(conf, min_active_sources=k, max_active_sources=k)
    acc = MeanOverMask()
    tp = fp = fn = 0
    rde_sum, rde_pairs = 0.0, 0
    for wave, y_doa, onoff_gt in _loader(conf):
        wave, y_doa, onoff_gt = wave.to(device), y_doa.to(device), onoff_gt.to(device)
        doa, dist_logits, onoff_logits = net(wave)                          # [B, S, T, ...], raw slot order
        B, S, Tm, _ = doa.shape
        if onoff_gt.shape[-1] != Tm:                                        # a_j(t) on the model frame grid
            onoff_gt = F.interpolate(onoff_gt.float(), size=Tm, mode='nearest')
        present = y_doa.norm(dim=-1) > 1e-6                                 # [B, S]
        active = (onoff_gt > 0.5) & present.unsqueeze(-1)                   # a_j(t) = 1, [B, S, T]

        s, n = matched_pair_rde(doa, onoff_logits, dist_logits, y_doa, active, net.dist_centers)
        rde_sum, rde_pairs = rde_sum + s, rde_pairs + n

        # clip-level slot-to-source alignment; slot outputs are reordered to the ground-truth order
        perm = net.assign_slots(doa.mean(dim=2), y_doa)                     # [B, S]: source -> slot
        doa = torch.gather(doa, 1, perm.view(B, S, 1, 1).expand(B, S, Tm, 3))
        onoff_logits = torch.gather(onoff_logits, 1, perm.view(B, S, 1).expand(B, S, Tm))
        dist_logits = torch.gather(dist_logits, 1, perm.view(B, S, 1, 1).expand(B, S, Tm, dist_logits.shape[-1]))

        errs = direction_errors(doa, y_doa.unsqueeze(2).expand(B, S, Tm, 3))
        errs['Dist.'] = dist_logits.argmax(-1) == net.distance_class(y_doa).unsqueeze(2).expand(B, S, Tm)
        acc.add(errs, active)

        detected = torch.sigmoid(onoff_logits) > 0.5                        # a_hat_j(t) > 0.5
        tp += int((detected & active).sum().item())
        fp += int((detected & ~active).sum().item())
        fn += int((~detected & active).sum().item())
    res = acc.result()
    res['RDE'] = rde_sum / max(rde_pairs, 1)
    res['LR'] = 100.0 * tp / max(tp + fn, 1)
    res['F1'] = 100.0 * 2 * tp / max(2 * tp + fp + fn, 1)
    return res


def evaluate(conf, net, device):
    """Scores `net` on the test split and prints one row per source count k (columns as in the paper
    tables). Attention dropout stays active at inference (as trained and evaluated in the paper), so
    the CUDA generator is reseeded with `seed` first; results are then reproducible for a given batch
    size and GPU type."""
    net.eval()
    torch.manual_seed(conf['seed'])
    t0 = time.time()
    if conf['n_sources'] == 1:
        rows = {1: evaluate_single(conf, net, device)}
    else:
        # The paper's multi-source table was computed with TF32 matrix multiplications.
        torch.set_float32_matmul_precision('high')
        rows = {k: evaluate_multisrc(conf, net, device, k) for k in (1, 2, 3)}
    cols = list(next(iter(rows.values())))
    print(f'\n[{datetime.now()}] test results ({conf["test_len"]} scenes per row, {time.time() - t0:.0f} s)')
    print(f'{"k":>2} ' + ' '.join(f'{c:>8}' for c in cols))
    for k, r in rows.items():
        print(f'{k:>2} ' + ' '.join(f'{r[c]:8.3f}' if c == 'RDE' else f'{r[c]:8.2f}' for c in cols))
    return rows
