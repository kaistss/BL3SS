# Builds build/libsaf_magls_wrapper.so (conf.SAF_LIB) from saf_magls_wrapper.cpp and the Spatial Audio
# Framework (SAF, ISC license) cloned into Spatial_Audio_Framework/; see the Data section of the README.
cmake_minimum_required(VERSION 3.16)
project(saf_magls_wrapper_project C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# SAF performance library selection
set(SAF_PERFORMANCE_LIB SAF_USE_OPEN_BLAS_AND_LAPACKE CACHE STRING "")

# Add SAF
add_subdirectory(Spatial_Audio_Framework)

# Wrapper shared library
add_library(saf_magls_wrapper SHARED
    saf_magls_wrapper.cpp
)

target_include_directories(saf_magls_wrapper PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/Spatial_Audio_Framework/framework/include
    ${CMAKE_CURRENT_SOURCE_DIR}/Spatial_Audio_Framework/framework/modules/saf_hoa
)

target_link_libraries(saf_magls_wrapper PRIVATE saf)
