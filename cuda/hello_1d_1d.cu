#include <stdio.h>
#include <cuda.h>

// 编译：nvcc hello_1d_1d.cu -o hello_1d_1d

__global__ void hello_1d_1d()
{
    // threadIdx, blockIdx为内置变量，获取thead的id和block的id
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // 线性ID
    int tid_line = threadIdx.x + blockIdx.x * blockDim.x;

    printf("Hello Thread:(%d, %d, %d)!\n", bid, tid, tid_line);

    // gridDim和BlockDim为内置变量，描述启动内核的(grid, block)逻辑视图
    printf("Layout:(%d, %d)!\n", gridDim.x, blockDim.x);
}

int main()
{
    // 一维grid和一维block
    hello_1d_1d<<<3, 2>>>();

    // 如果没有下面的同步语句，则没有打印
    cudaDeviceSynchronize();

    return 0;
}