#include <stdio.h>
#include <cuda.h>

// 编译：nvcc hello_1d_2d.cu -o hello_1d_2d

__global__ void hello_1d_2d()
{
    // threadIdx, blockIdx为内置变量，获取thead的id和block的id
    int tidx = threadIdx.x;
    int tidy = threadIdx.y;
    int bid = blockIdx.x;

    // 线性ID
    int tid_line = threadIdx.x + threadIdx.y * blockDim.x + blockIdx.x * blockDim.x * blockDim.y;

    printf("Hello Thread:(%d, %dx%d, %d)!\n", bid, tidx, tidy, tid_line);

    // gridDim和BlockDim为内置变量，描述启动内核的(grid, block)逻辑视图
    printf("Layout:(%d, %dx%d)!\n", gridDim.x, blockDim.x, blockDim.y);
}

int main()
{
    // 一维grid和二维block
    int grid = 2;
    dim3 block(3, 2);
    hello_1d_2d<<<grid, block>>>();

    // 如果没有下面的同步语句，则没有打印
    cudaDeviceSynchronize();

    return 0;
}