// chatak's BeAR extension: cloud optical depths on the GPU, and device memory helpers.
// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef CHATAK_BEAR_EXT_CLOUD_KERNELS_H
#define CHATAK_BEAR_EXT_CLOUD_KERNELS_H

#include <cstddef>

namespace chatak_ext {

// True if this build has CUDA (cloud_kernels.cu), false for the CPU stand-ins (cloud_kernels_cpu.cpp).
bool hasCuda();

float* deviceAlloc(size_t nb_values);
void deviceFree(float*& data);
void copyToDevice(float* device_data, const float* host_data, size_t nb_values);

// Layer cloud optical depths, layer-major in BeAR's wavenumber order (the layout of BeAR's cloud_optical_depths_dev):
//   tau[l * nb_spectral + w] = grey[l] + sum_s haze_coeff[l * nb_haze + s] * cross_sections[s * nb_spectral + w]
// grey (nb_layers values) and haze_coeff (nb_layers x nb_haze) are device arrays and may be nullptr (no term).
void cloudOpticalDepthGPU(
  float* tau_dev,
  const float* grey_dev,
  const float* haze_coeff_dev,
  const float* cross_sections_dev,
  size_t nb_layers,
  size_t nb_spectral,
  size_t nb_haze);

}

#endif
