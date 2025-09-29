#include <float.h>
#include <stdlib.h>
#include <stdio.h>
#include <cuda.h>
#include <torch/extension.h>
#include <torch/types.h>

// 一维Grid和一维Block
#define tid_1d_1d() (threadIdx.x + blockIdx.x * blockDim.x)

__global__ void vec_add(float *a, float *b, float *r, int N)
{
    int i = tid_1d_1d();
    if (i < N)
    {
        // 防止线程越界，线程数量可能多于N
        r[i] = a[i] + b[i];
    }
}

void vec_add_launcher(torch::Tensor a, torch::Tensor b, torch::Tensor r, int N)
{
    float *a_ = a.data_ptr<float>();
    float *b_ = b.data_ptr<float>();
    float *r_ = r.data_ptr<float>();

    vec_add<<<(N + 255) / 256, 256>>>(a_, b_, r_, N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("vec_add", &vec_add_launcher, "vector add");
}