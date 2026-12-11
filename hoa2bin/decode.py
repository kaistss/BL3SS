"""MagLS (SAF) binaural decoder of the HOA reverberant tail, and HRTF loading."""
import ctypes

import numpy as np
import scipy.fft as fft
import scipy.signal as signal
import torch
import torch.fft as torch_fft
import h5py

from conf import FS_HOA, HOA_ORDER, SAF_LIB

def resample(sig, fs_in, fs_out, axis=1):
    g = np.gcd(int(fs_out), int(fs_in))
    up = int(fs_out // g)
    down = int(fs_in // g)
    return signal.resample_poly(sig, up, down, axis=axis)

def load_hrtf(sofa_file):
    with h5py.File(sofa_file, 'r') as f:
        src_pos = f['SourcePosition'][:]
        if 'Data.SamplingRate' in f.keys():
            fs_hrtf = f['Data.SamplingRate'][0]
        else:
            fs_hrtf = f['SamplingRate'][0]
        
        # Load Raw IR [Measurement x Rec x Time]
        ir_data = f['Data.IR'][:]
    
    ir_full_resampled = resample(ir_data, fs_hrtf, FS_HOA, axis=2)

    return ir_full_resampled, src_pos

def get_saf_filters(ir_full_resampled, N_fft, src_pos): 
    lib = ctypes.cdll.LoadLibrary(SAF_LIB)
    lib.saf_magls_wrapper.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),  # hrtf_real
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),  # hrtf_imag
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),  # hrtf_dirs_deg
        ctypes.c_int,  # N_dirs
        ctypes.c_int,  # N_bands
        ctypes.c_int,  # order
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),  # freqVector
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),  # weights
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),  # dec_real
        np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS"),  # dec_imag
    ]

    hrtf_rfft = fft.rfft(ir_full_resampled, n=N_fft, axis=2) # [N_dirs, 2, N_bands]
    # SAF wants [N_bands, 2, N_dirs]
    hrtfs = np.transpose(hrtf_rfft, (2, 1, 0)).astype(np.complex64)

    freq_vector = fft.rfftfreq(N_fft, d=1.0 / FS_HOA)
    N_bands, _, N_dirs = hrtfs.shape
    N_sh = (HOA_ORDER + 1) ** 2


    # Quadrature weights of the HRTF grid: cos(elevation) / (number of points on that elevation ring)
    elevations = src_pos[:, 1]
    unique_els, counts = np.unique(elevations, return_counts=True)
    el_to_count = dict(zip(unique_els, counts))
    raw_weights = []
    for el in elevations:
        # Cosine of latitude weighting for the spherical grid
        w_base = np.cos(np.deg2rad(min(el, 89.9))) 
        raw_weights.append(w_base / el_to_count[el])
    weights = np.ascontiguousarray(np.array(raw_weights, dtype=np.float32))
    weights /= np.sum(weights)

    hrtf_real = np.ascontiguousarray(hrtfs.real.reshape(-1).astype(np.float32))
    hrtf_imag = np.ascontiguousarray(hrtfs.imag.reshape(-1).astype(np.float32))
    hrtf_dirs_deg = np.ascontiguousarray(src_pos[:, :2].astype(np.float32).reshape(-1))
    freq_vec = np.ascontiguousarray(freq_vector.astype(np.float32))

    dec_real = np.empty(N_bands * 2 * N_sh, dtype=np.float32)
    dec_imag = np.empty(N_bands * 2 * N_sh, dtype=np.float32)

    lib.saf_magls_wrapper(
        hrtf_real,
        hrtf_imag,
        hrtf_dirs_deg,
        N_dirs,
        N_bands,
        HOA_ORDER,
        freq_vec,
        weights,
        dec_real,
        dec_imag
    )

    D_magls = (dec_real + 1j * dec_imag).reshape(N_bands, 2, N_sh).astype(np.complex64)
    # SAF's getBinDecoder_MAGLS stores conjf(B) in decMtx. Conjugate back for direct application.
    D_magls = np.conj(D_magls)

    # Normalization: Decoder = pinv(Y) @ H.
    # SAF uses N3D*sqrt(4pi). Our convention is orthonormal/sqrt(2n+1).
    # Correct scale: D_ours = D_SAF * sqrt(4pi) * sqrt(2n+1)
    col = 0
    for n in range(HOA_ORDER + 1):
        norm = np.sqrt(4.0 * np.pi) * np.sqrt(2 * n + 1)
        ncols = 2 * n + 1
        D_magls[:, :, col:col+ncols] *= norm
        col += ncols
    
    return torch.from_numpy(D_magls)

def process_hoa(hoa_sig, N_fft, L_hrtf_new, M_head, D_magls):
    # hoa_sig: [81 x T]
    hoa_rotated = torch.matmul(M_head, hoa_sig) # [81 x T]

    # Use rfft for real input, produces [81 x N_bands] where N_bands = N_fft//2 + 1
    hoa_f = torch_fft.rfft(hoa_rotated, n=N_fft, dim=1)

    # D_magls: [N_bands x 2 x 81], hoa_f: [81 x N_bands]
    # Map: f=N_bands, e=Ear(2), k=HOA(81)
    # Output Ear frequency domain: [Ear x N_bands]
    bin_f = torch.einsum('fek,kf->ef', D_magls, hoa_f)

    # Convert back to real time-domain signal
    bin_sig = torch_fft.irfft(bin_f, n=N_fft, dim=1)
    
    final_len = hoa_sig.shape[1] + L_hrtf_new - 1
    bin_sig = bin_sig[:, :final_len].cpu().numpy().T # [T x 2]

    return bin_sig
