#include <stdio.h>
#include <cuda.h>

// 一维Grid和一维Block
#define tid_1d_1d() (threadIdx.x + blockIdx.x * blockDim.x)

__global__ void vec_add(int *a, int *b, int *r, int N)
{
    int i = tid_1d_1d();
    if (i < N)
    {
        // 防止线程越界，线程数量可能多于N
        r[i] = a[i] + b[i];
    }
}

int main()
{
    // cudaSetDevice(0);

    constexpr int N = 1024;
    constexpr int SIZE = sizeof(int) * N;

    int *a, *b, *r;
    int *a_, *b_, *r_;

    a = (int *)malloc(SIZE);
    b = (int *)malloc(SIZE);
    r = (int *)malloc(SIZE);

    for (int i = 0; i < N; i++)
    {
        a[i] = i;
        b[i] = i + 1;
        r[i] = 0;
    }

    // malloc gpu global memory
    cudaMalloc(&a_, SIZE);
    cudaMalloc(&b_, SIZE);
    cudaMalloc(&r_, SIZE);

    // copy to gpu GM
    cudaMemcpy(a_, a, SIZE, cudaMemcpyHostToDevice);
    cudaMemcpy(b_, b, SIZE, cudaMemcpyHostToDevice);

    vec_add<<<(N + 255) / 256, 256>>>(a_, b_, r_, N);

    // cudaMemcpy包括了同步，可以省略
    cudaDeviceSynchronize();

    // copy back result from gpu GM
    cudaMemcpy(r, r_, SIZE, cudaMemcpyDeviceToHost);

    // check result
    for (int i = 0; i < N; i++)
    {
        if (r[i] != a[i] + b[i])
        {
            printf("vector add error\n");
            abort();
        }
    }

    // free memory
    cudaFree(a_);
    cudaFree(b_);
    cudaFree(r_);

    free(a);
    free(b);
    free(r);

    return 0;
}