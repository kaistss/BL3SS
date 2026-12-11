// saf_magls_wrapper.h
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void saf_magls_wrapper(
    float* hrtf_real,     // [N_bands * 2 * N_dirs]
    float* hrtf_imag,     // [N_bands * 2 * N_dirs]
    float* hrtf_dirs_deg, // [N_dirs * 2]
    int N_dirs,
    int N_bands,
    int order,
    float* freqVector,    // [N_bands]
    float* weights,       // [N_dirs] or NULL
    float* dec_real,      // [N_bands * 2 * (order+1)^2]
    float* dec_imag       // [N_bands * 2 * (order+1)^2]
);

#ifdef __cplusplus
}
#endif
