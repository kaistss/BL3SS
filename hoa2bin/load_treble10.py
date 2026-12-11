"""Treble10-RIR HOA8 parquet reader for generate_hybrid.py.

Yields per source-receiver RIR: the 81-channel (ACN/SN3D) HOA impulse response
[81, T] at 32 kHz plus the room/source/receiver metadata needed for labeling.
"""
import os, io, ast, glob
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from conf import TREBLE_HOA_DIR
N_CH_HOA8 = 81                                    # (8+1)^2

_META_COLS = ['audio', 'Room', 'Source Label', 'Source Position',
              'Receiver Label', 'Receiver Position', 'Receiver Type']


def _parse_pos(s):
    """'[-2.950, -1.100, 1.350]' -> np.array([x, y, z])."""
    return np.asarray(ast.literal_eval(s), dtype=np.float64)


def iter_treble10_hoa(parquet_dir=TREBLE_HOA_DIR, n_ch=N_CH_HOA8, batch_size=8, limit=None, rooms=None):
    """Stream HOA8 RIRs (only rooms in `rooms` if given; checked before decoding audio). Each item:
        hoa      [n_ch, T] float32   (ACN/SN3D, 32 kHz)
        sr       int
        room, src_label, rec_label   str
        src_pos, rec_pos             np.array[3] (room coords, metres)
        vec = src_pos - rec_pos      source direction in the ambisonic frame
    """
    files = sorted(glob.glob(os.path.join(parquet_dir, 'rir_hoa8-*.parquet')))
    if not files:
        raise FileNotFoundError(f'no rir_hoa8-*.parquet in {parquet_dir}')
    n = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=batch_size, columns=_META_COLS):
            cols = {c: batch.column(c) for c in batch.schema.names}
            for i in range(batch.num_rows):
                if rooms is not None and cols['Room'][i].as_py() not in rooms:
                    continue
                au = cols['audio'][i].as_py()
                arr, sr = sf.read(io.BytesIO(au['bytes']), dtype='float32')   # [T, 81]
                if arr.ndim == 1:
                    arr = arr[:, None]
                hoa = np.ascontiguousarray(arr[:, :n_ch].T)                   # [81, T]
                src_pos = _parse_pos(cols['Source Position'][i].as_py())
                rec_pos = _parse_pos(cols['Receiver Position'][i].as_py())
                yield {
                    'hoa': hoa, 'sr': int(sr),
                    'room': cols['Room'][i].as_py(),
                    'src_label': cols['Source Label'][i].as_py(),
                    'rec_label': cols['Receiver Label'][i].as_py(),
                    'src_pos': src_pos, 'rec_pos': rec_pos,
                    'vec': src_pos - rec_pos,
                    'path': au.get('path'),
                }
                n += 1
                if limit and n >= limit:
                    return


if __name__ == '__main__':
    it = iter_treble10_hoa(limit=3)
    for r in it:
        print(f"{r['room']} {r['src_label']}->{r['rec_label']}  hoa{r['hoa'].shape} sr{r['sr']} "
              f"vec={np.round(r['vec'],2)} path={r['path']}")
