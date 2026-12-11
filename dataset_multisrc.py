"""On-the-fly binaural mixtures from the Treble10 BRIRs (rendered by hoa2bin/); paper: Results >
Datasets > "Simulated Data for Training and Evaluation" (7 training rooms, 3 unseen test rooms,
AudioSet dry sources, KU100 anechoic scenes added to training) and Supplement C.

One scene = one (room, receiver, head orientation) directory `brir_root/<split>/<Room>/<Receiver>/<az_el>/`
holding up to five source BRIRs `S<i>_x<X>_y<Y>_z<Z>.wav` (x, y, z: source position relative to the
head, m). k sources (min_active_sources <= k <= max_active_sources) are drawn from it, each convolved
with a different dry clip (`clip_seconds` at `resample_fs`), normalized to equal RMS and summed; the
mixture is peak-normalized to 0.99.

Returns (wave [2, N], y_doa [S, 3]) for n_sources = 1, and additionally onoff [S, T_stft] for
n_sources = S > 1. Slots of absent sources are zeros. y_doa is the source position in metres: its
direction is the DOA target p_j and its norm the distance r. onoff is the ground-truth activity a_j(t)
(paper: Results > Training Details): a frame is active when the source's binaural RMS amplitude
sqrt(rms_L^2 + rms_R^2) (STFT framing) exceeds `onoff_thresh` (0.3, "30% of the maximum") x its own
maximum in the clip. In KU100 scenes the RMS of the mean of the two channels is used instead.

Training scenes are freshly random on every call; validation and test scenes are fixed per index.
With `ku100_aug`, a training scene is replaced with probability `ku100_prob` by an anechoic scene
rendered with the KU100 HRIRs (full-sphere directions, distance label drawn from KU100_DISTANCES).
"""
import glob
import os
import pickle
import random
import re

import h5py
import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve, resample_poly
from torch.utils.data import Dataset

_FN_RE = re.compile(r'S(\d+)_x(-?\d+(?:\.\d+)?)_y(-?\d+(?:\.\d+)?)_z(-?\d+(?:\.\d+)?)\.wav$')
KU100_DISTANCES = [0.5, 1.0, 1.5, 2.0]


class MultiSrcOnTheFlyDataset(Dataset):
    def __init__(self, conf, split):
        assert split in ('train', 'val', 'test')
        self.random_scenes = split == 'train'
        self.sr = conf['resample_fs']
        self.n_out = int(self.sr * conf['clip_seconds'])
        self.s_max = conf['n_sources']
        self.min_active = conf['min_active_sources']
        self.max_active = conf['max_active_sources']
        self.epoch_len = conf[f'{split}_len' if split != 'train' else 'epoch_len']
        self.return_onoff = self.s_max > 1
        self.n_fft, self.n_hop = conf['n_fft'], conf['n_hop']
        self.t_frames = self.n_out // self.n_hop + 1                      # STFT frames (center=True)
        self.onoff_thresh = conf['onoff_thresh'] if self.return_onoff else None
        self.base_seed = conf['seed'] + {'train': 0, 'val': 5000, 'test': 10000}[split]

        brir_split = 'test' if split == 'test' else 'train'               # val: held-out scenes of the train rooms
        self.brir_root = os.path.join(conf['brir_root'], brir_split)
        dry_dir = conf['test_audio_dir'] if split == 'test' else conf['train_audio_dir']
        self.dry_paths = sorted(glob.glob(os.path.join(dry_dir, '*.wav')))
        if not self.dry_paths:
            raise ValueError(f'No dry audio in {dry_dir}')

        cache = os.path.join(conf['index_cache_dir'], f'msrc_brir_dirs_{brir_split}.pkl')
        if os.path.exists(cache):
            with open(cache, 'rb') as f:
                self.leaf_dirs = pickle.load(f)
        else:
            self.leaf_dirs = [d for d in sorted(glob.glob(os.path.join(self.brir_root, '*', '*', '*')))
                              if os.path.isdir(d)]
            with open(cache, 'wb') as f:
                pickle.dump(self.leaf_dirs, f)
        if not self.leaf_dirs:
            raise ValueError(f'No BRIR directories under {self.brir_root}')

        self.ku100 = None
        if split == 'train' and conf['ku100_aug']:
            self.ku100 = KU100Anechoic(conf['ku100_sofa'], self.sr)
            self.ku100_prob = conf['ku100_prob']
        print(f'[data] {split}: {len(self.dry_paths)} dry clips, {len(self.leaf_dirs)} BRIR directories, '
              f'{self.epoch_len} scenes, KU100 {"on" if self.ku100 else "off"}')

    def __len__(self):
        return self.epoch_len

    def _load_dry(self, path, rng):
        """Mono dry clip of n_out samples: a random window with RMS >= 0.5 x the clip RMS
        (up to 12 tries, else the most energetic one tried); shorter clips are zero-padded."""
        dry, fs = sf.read(path)
        if dry.ndim > 1:
            dry = dry.mean(axis=1)
        if fs != self.sr:
            dry = resample_poly(dry, self.sr, fs)
        n = self.n_out
        if len(dry) > n:
            g_rms = np.sqrt(np.mean(dry ** 2)) + 1e-8
            best_s, best_r = 0, -1.0
            for _ in range(12):
                s = rng.randint(0, len(dry) - n)
                r = np.sqrt(np.mean(dry[s:s + n] ** 2))
                if r >= 0.5 * g_rms:
                    best_s = s
                    break
                if r > best_r:
                    best_r, best_s = r, s
            dry = dry[best_s:best_s + n]
        elif len(dry) < n:
            dry = np.pad(dry, (0, n - len(dry)))
        return dry.astype(np.float32)

    def _frame_rms(self, sig):
        """Per-frame RMS on the model's STFT framing (window n_fft, hop n_hop, centered)."""
        x = np.pad(sig.astype(np.float32), (self.n_fft // 2, self.n_fft // 2))
        frames = np.lib.stride_tricks.sliding_window_view(x, self.n_fft)[::self.n_hop]
        rms = np.sqrt((frames ** 2).mean(axis=1)).astype(np.float32)
        return rms[:self.t_frames] if len(rms) >= self.t_frames else np.pad(rms, (0, self.t_frames - len(rms)))

    def _onoff(self, rms):
        m = rms.max()
        if m < 1e-4:
            return np.zeros(self.t_frames, dtype=np.float32)
        return (rms / m > self.onoff_thresh).astype(np.float32)

    def _output(self, mix, y_doa, onoff):
        out = (torch.from_numpy(mix.T).float(), torch.from_numpy(y_doa).float())
        return out + (torch.from_numpy(onoff).float(),) if self.return_onoff else out

    def __getitem__(self, idx):
        rng = random.Random() if self.random_scenes else random.Random(self.base_seed + idx)
        y_doa = np.zeros((self.s_max, 3), dtype=np.float32)
        onoff = np.zeros((self.s_max, self.t_frames), dtype=np.float32)

        if self.ku100 is not None and rng.random() < self.ku100_prob:
            k = rng.randint(self.min_active, self.max_active)
            mix, y_k, monos = self.ku100.scene(rng, k, self._load_dry, self.dry_paths, self.n_out)
            y_doa[:len(y_k)] = y_k
            for i, mono in enumerate(monos):
                onoff[i] = self._onoff(self._frame_rms(mono))
            return self._output(mix, y_doa, onoff)

        leaf = self.leaf_dirs[rng.randrange(len(self.leaf_dirs))]
        brirs = [f for f in os.listdir(leaf) if _FN_RE.search(f)]
        if not brirs:
            return self.__getitem__((idx + 1) % self.epoch_len)
        k = rng.randint(self.min_active, min(self.max_active, len(brirs)))
        mix = np.zeros((self.n_out, 2), dtype=np.float32)
        for i, name in enumerate(rng.sample(brirs, k)):
            m = _FN_RE.search(name)
            brir, fs = sf.read(os.path.join(leaf, name))
            if fs != self.sr:
                brir = resample_poly(brir, self.sr, fs, axis=0)
            if brir.ndim == 1:
                brir = np.stack([brir, brir], axis=1)
            dry = self._load_dry(self.dry_paths[rng.randrange(len(self.dry_paths))], rng)
            src = np.stack([fftconvolve(dry, brir[:, 0])[:self.n_out],
                            fftconvolve(dry, brir[:, 1])[:self.n_out]], axis=1)
            src = src / (np.sqrt(np.mean(src ** 2)) + 1e-8)                # equal-RMS sources
            mix[:src.shape[0]] += src
            if self.return_onoff:
                onoff[i] = self._onoff(np.sqrt(self._frame_rms(src[:, 0]) ** 2 + self._frame_rms(src[:, 1]) ** 2))
            y_doa[i] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
        peak = np.abs(mix).max()
        if peak > 0:
            mix = mix * (0.99 / peak)
        return self._output(mix, y_doa, onoff)


class KU100Anechoic:
    """Anechoic scenes rendered with the KU100 HRIRs of a SOFA file (Data.IR, SourcePosition)."""
    def __init__(self, sofa_path, sr):
        with h5py.File(sofa_path, 'r') as f:
            ir = np.array(f['Data.IR'])                                     # [M, 2, L]
            pos = np.array(f['SourcePosition'])                             # [M, 3] az, el (deg), r
            fs = float(np.array(f['Data.SamplingRate']).ravel()[0])
        if fs != sr:
            g = np.gcd(int(fs), int(sr))
            ir = resample_poly(ir, sr // g, int(fs) // g, axis=2)
        self.ir = ir.astype(np.float32)
        az, el = np.deg2rad(pos[:, 0] % 360.0), np.deg2rad(pos[:, 1])
        self.dirs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1).astype(np.float32)
        self.n = len(az)

    def scene(self, rng, k, load_dry, dry_paths, n_out):
        """Returns (mix [n_out, 2], y_doa [k, 3], per-source mono after RMS normalization)."""
        mix = np.zeros((n_out, 2), dtype=np.float32)
        y_doa, monos = [], []
        for j in rng.sample(range(self.n), k):
            dry = load_dry(dry_paths[rng.randrange(len(dry_paths))], rng)
            src = np.stack([fftconvolve(dry, self.ir[j, 0])[:n_out], fftconvolve(dry, self.ir[j, 1])[:n_out]], axis=1)
            src = src / (np.sqrt(np.mean(src ** 2)) + 1e-8)
            mix[:src.shape[0]] += src
            monos.append(src.mean(axis=1).astype(np.float32))
            y_doa.append(self.dirs[j] * float(rng.choice(KU100_DISTANCES)))
        peak = np.abs(mix).max()
        if peak > 0:
            mix = mix * (0.99 / peak)
        return mix, np.asarray(y_doa, dtype=np.float32), monos
