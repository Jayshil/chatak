// chatak's BeAR extension: cloud optical depths on the GPU (CUDA build).
// SPDX-License-Identifier: GPL-3.0-or-later
#include "cloud_kernels.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace chatak_ext {

static void check(const cudaError_t error, const char* what)
{
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("chatak BeAR extension, CUDA error in ") + what + ": "
                             + cudaGetErrorString(error));
}


bool hasCuda()
{
  return true;
}


float* deviceAlloc(size_t nb_values)
{
  float* data = nullptr;
  check(cudaMalloc(reinterpret_cast<void**>(&data), nb_values * sizeof(float)), "cudaMalloc");
  return data;
}


void deviceFree(float*& data)
{
  if (data != nullptr)
    cudaFree(data);
  data = nullptr;
}


void copyToDevice(float* device_data, const float* host_data, size_t nb_values)
{
  check(cudaMemcpy(device_data, host_data, nb_values * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy");
}


// one thread per (wavenumber, layer): blockIdx.y is the layer
__global__
void cloudOpticalDepthKernel(
  float* __restrict__ tau,
  const float* __restrict__ grey,
  const float* __restrict__ haze_coeff,
  const float* __restrict__ cross_sections,
  const int nb_spectral,
  const int nb_haze)
{
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  const int l = blockIdx.y;

  if (w >= nb_spectral)
    return;

  float value = (grey != nullptr) ? grey[l] : 0.0f;

  if (haze_coeff != nullptr)
    for (int s = 0; s < nb_haze; ++s)
      value += haze_coeff[l * nb_haze + s] * cross_sections[static_cast<size_t>(s) * nb_spectral + w];

  tau[static_cast<size_t>(l) * nb_spectral + w] = value;
}


void cloudOpticalDepthGPU(
  float* tau_dev,
  const float* grey_dev,
  const float* haze_coeff_dev,
  const float* cross_sections_dev,
  size_t nb_layers,
  size_t nb_spectral,
  size_t nb_haze)
{
  const int threads = 128;
  dim3 grid((nb_spectral + threads - 1) / threads, nb_layers);

  cloudOpticalDepthKernel<<<grid, threads>>>(
    tau_dev, grey_dev, haze_coeff_dev, cross_sections_dev, static_cast<int>(nb_spectral), static_cast<int>(nb_haze));

  check(cudaGetLastError(), "cloudOpticalDepthKernel");
}

}
