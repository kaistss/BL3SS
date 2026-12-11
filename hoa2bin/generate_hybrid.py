"""Treble10 HOA8 -> binaural, HYBRID decoder, head-rotation-grid augmented.

Per source-receiver RIR and per head orientation:
  direct : the direct-path window of the omni (W = ACN0, SN3D) channel convolved
           with the HRIR at the head-relative DoA (vec_rel = R_head^T (src-rec)).
           => exact ITD/ILD, no order-8 angular smearing.
  reverb : MagLS/SAF decode of the (rotated) HOA with the direct window removed.
  binaural = g_cal * direct + reverb.
g_cal (global) matches the HRIR-direct level to what MagLS produces for the same
direct, so the direct/reverb balance equals the plain-MagLS render (only the direct
SHAPE is upgraded). A plain order-8 MagLS decode compresses the ILD to about 1/3 of
the HRTF's, hence the exact-HRIR direct path.

All paths / grid come from conf.py; env vars override for quick runs:
  TARGET_ROOT, TREBLE_LIMIT, ROT_STRIDE, DIRECT_MS, CAL_N, FS_HOA,
  SOFA_FILE, TREBLE_HOA_DIR, ROOMS (comma list; filters the main loop only, so
  g_cal is still calibrated on the same first CAL_N RIRs as a full run),
  FILL_SOUTH_CAP=1 (for HRTF sets without data below some elevation, e.g. the MIT KEMAR
  set of the paper's cross-HRTF evaluation; see fill_south_cap)
Run via ./run.sh (sets LD_LIBRARY_PATH for the SAF .so).
"""
import os
import numpy as np
import torch
import scipy.signal as signal
from scipy.signal import fftconvolve
import soundfile as sf
from tqdm import tqdm

import conf
from conf import HOA_ORDER, FS_HOA
from rotation import precompute_rotation_matrices, euler2RotMtx
from utils import to_torch
import decode as D
from load_treble10 import iter_treble10_hoa

TARGET_ROOT = os.environ.get('TARGET_ROOT', conf.TARGET_ROOT)
SOFA_FILE = os.environ.get('SOFA_FILE', conf.SOFA_FILE)
TREBLE_HOA_DIR = os.environ.get('TREBLE_HOA_DIR', conf.TREBLE_HOA_DIR)
ROOMS = set(os.environ['ROOMS'].split(',')) if os.environ.get('ROOMS') else None
FILL_SOUTH_CAP = os.environ.get('FILL_SOUTH_CAP', '0') == '1'
LIMIT = int(os.environ.get('TREBLE_LIMIT', '0')) or None
ROT_STRIDE = int(os.environ.get('ROT_STRIDE', '1'))
DIRECT_MS = float(os.environ.get('DIRECT_MS', str(conf.DIRECT_MS)))
CAL_N = int(os.environ.get('CAL_N', str(conf.CAL_N)))
PRE_MS = 0.25                                           # start direct window slightly before the peak

USE_GPU = torch.cuda.is_available()
DEVICE = torch.device('cuda:0' if USE_GPU else 'cpu')


def fill_south_cap(ir, src_pos, step=10.0):
    """Extend an HRTF grid with no data below its lowest ring (e.g. MIT KEMAR stops at -40 deg) by
    copying the nearest-azimuth HRIR of that ring onto rings down to -90 deg. Without it the MagLS
    least-squares fit is unconstrained over the missing cap and the decoder blows up (KEMAR:
    max |coef| 43.9 vs 4.2 filled, KU100 1.8), inflating the reverb part."""
    el_min = src_pos[:, 1].min()
    ring = np.where(src_pos[:, 1] == el_min)[0]
    add_ir, add_pos = [], []
    for el in np.arange(el_min - step, -90.0 - 1e-6, -step):
        n = max(1, int(round(np.cos(np.deg2rad(el)) * len(ring))))
        for az in np.linspace(0.0, 360.0, n, endpoint=False):
            j = ring[np.argmin(np.abs((src_pos[ring, 0] - az + 180.0) % 360.0 - 180.0))]
            add_ir.append(ir[j]); add_pos.append([az, el, src_pos[j, 2]])
    if not add_ir:
        return ir, src_pos
    return np.concatenate([ir, np.array(add_ir, ir.dtype)]), np.concatenate([src_pos, np.array(add_pos, src_pos.dtype)])


def split_direct(hoa):
    """Return (W_direct_full[T], reverb_hoa[81,T]): W with only the direct window,
    and HOA with that window zeroed on all channels."""
    W = hoa[0]
    on = int(np.argmax(np.abs(W)))
    w0 = max(0, on - int(PRE_MS * FS_HOA / 1000))
    w1 = min(hoa.shape[1], on + int(DIRECT_MS * FS_HOA / 1000))
    Wd = np.zeros_like(W); Wd[w0:w1] = W[w0:w1]
    rev = hoa.copy(); rev[:, w0:w1] = 0.0
    return Wd, rev


def main():
    print(f'Device {DEVICE} | HRTF {os.path.basename(SOFA_FILE)} | target {TARGET_ROOT}')
    print(f'direct_ms {DIRECT_MS} | limit {LIMIT} | rot_stride {ROT_STRIDE} | rooms {sorted(ROOMS) if ROOMS else "all"}')
    os.makedirs(TARGET_ROOT, exist_ok=True)

    ir, src_pos = D.load_hrtf(SOFA_FILE)                 # [Ndir,2,L] @ FS_HOA, deg
    if FILL_SOUTH_CAP:
        n0 = len(src_pos); ir, src_pos = fill_south_cap(ir, src_pos)
        print(f'south-cap fill: {n0} -> {len(src_pos)} HRTF directions (lowest measured el {src_pos[:n0, 1].min():.0f})')
    L_hrtf = ir.shape[2]
    N_fft = 2 ** (int(2 * FS_HOA + L_hrtf - 1).bit_length())
    D_magls = D.get_saf_filters(ir, N_fft, src_pos).to(DEVICE)
    az = np.deg2rad(src_pos[:, 0]); el = np.deg2rad(src_pos[:, 1])
    hr_xyz = np.stack([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)], 1)  # +x front,+y left,+z up
    ir_L = np.ascontiguousarray(ir[:, 0, :]); ir_R = np.ascontiguousarray(ir[:, 1, :])

    def nearest(vec):
        v = vec / (np.linalg.norm(vec) + 1e-12)
        return int(np.argmax(hr_xyz @ v))

    ag, eg = np.meshgrid(np.deg2rad(np.arange(*conf.ROT_AZ)), np.deg2rad(np.arange(*conf.ROT_EL)))
    az_rot = ag.flatten()[::ROT_STRIDE]; el_rot = eg.flatten()[::ROT_STRIDE]
    M_head = precompute_rotation_matrices(az_rot, el_rot, HOA_ORDER, DEVICE)
    n_rot = len(az_rot)
    I = torch.eye(81, dtype=torch.float32, device=DEVICE)

    # ---- global calibration g_cal: rms(MagLS direct) / rms(HRIR direct) ----
    print(f'Calibrating direct level over {CAL_N} RIRs...')
    ratios = []
    for r in iter_treble10_hoa(TREBLE_HOA_DIR, limit=CAL_N):
        hoa = signal.resample_poly(r['hoa'], FS_HOA, r['sr'], axis=1).astype(np.float32)
        Wd, _ = split_direct(hoa)
        dir_hoa = hoa.copy(); dir_hoa[:, Wd == 0] = 0.0
        m_dir = D.process_hoa(to_torch(dir_hoa, DEVICE), N_fft, L_hrtf, I, D_magls)
        j = nearest(r['vec'])
        h_dir = np.stack([fftconvolve(Wd, ir_L[j]), fftconvolve(Wd, ir_R[j])], 1)
        rms_m = np.sqrt(np.mean(m_dir ** 2)); rms_h = np.sqrt(np.mean(h_dir ** 2))
        if rms_h > 1e-9:
            ratios.append(rms_m / rms_h)
    g_cal = float(np.median(ratios)) if ratios else 1.0
    print(f'g_cal = {g_cal:.4f}')

    # ---- main loop (room-normalised) ----
    cur_room, room_max, room_files = None, 0.0, []

    def finalize(room):
        nonlocal room_max, room_files
        if room is not None and room_max > 0:
            s = 0.99 / room_max
            for fp in tqdm(room_files, desc=f'norm {room}', leave=False):
                d, fs = sf.read(fp); sf.write(fp, d * s, fs, subtype='FLOAT')
            print(f'   {room}: normalised {len(room_files)} files (scale {s:.4f})', flush=True)
        room_max, room_files = 0.0, []

    for r in iter_treble10_hoa(TREBLE_HOA_DIR, limit=LIMIT, rooms=ROOMS):
        if r['room'] != cur_room:
            finalize(cur_room); cur_room = r['room']
        hoa = signal.resample_poly(r['hoa'], FS_HOA, r['sr'], axis=1).astype(np.float32)
        Wd, rev = split_direct(hoa)
        rev_t = to_torch(rev, DEVICE)
        with torch.no_grad():
            for ri in range(n_rot):
                a, e = float(az_rot[ri]), float(el_rot[ri])
                vec_rel = euler2RotMtx(a, -e, 0).T @ r['vec']
                j = nearest(vec_rel)
                dL = fftconvolve(Wd, ir_L[j]); dR = fftconvolve(Wd, ir_R[j])
                direct_bin = g_cal * np.stack([dL, dR], 1)
                reverb_bin = D.process_hoa(rev_t, N_fft, L_hrtf, M_head[ri], D_magls)
                T = min(len(direct_bin), len(reverb_bin))
                binaural = direct_bin[:T] + reverb_bin[:T]
                m = float(np.max(np.abs(binaural)))
                if m > room_max:
                    room_max = m
                az_deg = int(round(np.degrees(a) / 10) * 10)
                el_deg = int(round(np.degrees(e) / 10) * 10)
                out_dir = os.path.join(TARGET_ROOT, r['room'], r['rec_label'],
                                       f'az{az_deg:03d}_el{el_deg:+03d}')
                os.makedirs(out_dir, exist_ok=True)
                fp = os.path.join(out_dir,
                                  f"{r['src_label']}_x{vec_rel[0]:.2f}_y{vec_rel[1]:.2f}_z{vec_rel[2]:.2f}.wav")
                sf.write(fp, binaural, FS_HOA, subtype='FLOAT')
                room_files.append(fp)
    finalize(cur_room)
    print('Done.')


if __name__ == '__main__':
    main()
