// C entry point for SAF's getBinDecoder_MAGLS, called through ctypes by decode.get_saf_filters().
#include "saf.h"
#include "saf_externals.h"
#include "saf_hoa_internal.h"
#include "saf_magls_wrapper.h"

#include <vector>

extern "C" void saf_magls_wrapper(
    float* hrtf_real,
    float* hrtf_imag,
    float* hrtf_dirs_deg,
    int N_dirs,
    int N_bands,
    int order,
    float* freqVector,
    float* weights,
    float* dec_real,
    float* dec_imag
){
    const int N_sh = (order + 1) * (order + 1);

    std::vector<float_complex> hrtfs(N_bands * 2 * N_dirs);
    std::vector<float_complex> decMtx(N_bands * 2 * N_sh);

    for (int i = 0; i < N_bands * 2 * N_dirs; ++i) {
        hrtfs[i] = cmplxf(hrtf_real[i], hrtf_imag[i]);
    }

    getBinDecoder_MAGLS(
        hrtfs.data(),
        hrtf_dirs_deg,
        N_dirs,
        N_bands,
        order,
        freqVector,
        weights,
        decMtx.data()
    );

    for (int i = 0; i < N_bands * 2 * N_sh; ++i) {
        dec_real[i] = decMtx[i].real();
        dec_imag[i] = decMtx[i].imag();
    }
}
