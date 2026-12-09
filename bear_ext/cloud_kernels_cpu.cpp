// chatak's BeAR extension: stand-ins for the CUDA functions in a build without CUDA (the extension then only
// computes on the CPU; use_gpu = true is refused when the engine is built).
// SPDX-License-Identifier: GPL-3.0-or-later
#include "cloud_kernels.h"

#include <stdexcept>

namespace chatak_ext {

static void noCuda()
{
  throw std::runtime_error("chatak's BeAR extension was built without CUDA: use_gpu must be false.");
}

bool hasCuda() { return false; }

float* deviceAlloc(size_t) { noCuda(); return nullptr; }

void deviceFree(float*& data) { data = nullptr; }

void copyToDevice(float*, const float*, size_t) { noCuda(); }

void cloudOpticalDepthGPU(float*, const float*, const float*, const float*, size_t, size_t, size_t) { noCuda(); }

}
