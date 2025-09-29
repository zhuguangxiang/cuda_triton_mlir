
#include <stdio.h>
#include <cuda.h>
#include <iostream>

// 编译：nvcc hello.cu -o hello

__global__ void hello()
{
    printf("Hello CUDA!\n");
}

int main()
{
    int dev = 0;
    cudaDeviceProp devProp;
    cudaGetDeviceProperties(&devProp, dev);
    std::cout << "使用GPU device " << dev << ": " << devProp.name << std::endl;
    std::cout << "SM的数量:" << devProp.multiProcessorCount << std::endl;
    std::cout << "每个线程块的共享内存大小：" << devProp.sharedMemPerBlock / 1024.0 << " KB" << std::endl;
    std::cout << "每个线程块的最大线程数: " << devProp.maxThreadsPerBlock << std::endl;
    std::cout << "每个SM的最大线程数: " << devProp.maxThreadsPerMultiProcessor << std::endl;
    std::cout << "每个SM的最大线程束数: " << devProp.maxThreadsPerMultiProcessor / devProp.warpSize << std::endl;
    std::cout << "warp size:" << devProp.warpSize << std::endl;
    std::cout << "major:minor:" << devProp.major << ":" << devProp.minor << std::endl;
    std::cout << "overlap:" << devProp.deviceOverlap << std::endl;
    std::cout << "kernels:" << devProp.concurrentKernels << std::endl;
    std::cout << "gm:" << devProp.totalGlobalMem / 1024 / 1024 / 1024 << std::endl;

    // grid里面一个block，每个block里面一个线程，所以打印一次
    // 改变grid的值或者block的值，可以打印多次
    hello<<<1, 1>>>();

    // 如果没有下面的同步语句，则没有打印
    cudaDeviceSynchronize();

    return 0;
}