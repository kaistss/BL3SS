# ============================ hoa2bin configuration ============================
# All data locations are just paths — edit these, no files are bundled.
import os
_HERE = os.path.dirname(os.path.abspath(__file__))

# --- ambisonics / audio ---
HOA_ORDER = 8                  # Treble10 HOA is 8th order (ACN/SN3D, 81 ch)
FS_HOA    = int(os.environ.get('FS_HOA', 16000))   # output sampling rate (HRTF + HOA resampled to this); env override e.g. 32000

# --- paths (EDIT THESE) ---
TREBLE_HOA_DIR = '/path/to/Treble10-RIR/data'          # rir_hoa8-*.parquet dir
SOFA_FILE      = '/path/to/hrtf/KU100_HRIR_L2702.sofa'  # HRTF (SOFA); e.g. Neumann KU100 Lebedev-2702 (any full-sphere SOFA works)
TARGET_ROOT    = '/path/to/Treble10-RIR/binaural_split'  # output dir; this becomes BL3SS's brir_root
SAF_LIB        = os.path.join(_HERE, 'build', 'libsaf_magls_wrapper.so')         # SAF MagLS .so, built by CMakeLists.txt (README, Data)
OPENBLAS_DIR   = '/path/to/openblas/lib'  # for LD_LIBRARY_PATH

# --- head-rotation augmentation grid (start, stop, step) in degrees ---
ROT_AZ    = (0, 360, 10)       # azimuth   0..350, 10 deg -> 36
ROT_EL    = (-30, 70, 10)      # elevation -30..60, 10 deg -> 10  (=> 360 orientations)

# --- hybrid decoding ---
DIRECT_MS = 4.0                # direct-path window length (ms) taken from the omni (W) channel
CAL_N     = 40                 # #RIRs used to calibrate direct-vs-reverb level (g_cal)
