
import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

# load cuda kernel as python module
lib = load(name="vec_add", sources=["vec_add_py.cu"])
print("CUDA kernel loaded")

a = torch.randn(10000, device="cuda")
b = torch.randn(10000, device="cuda")
c = torch.empty(10000, device="cuda")

lib.vec_add(a, b, c, 10000)
print("CUDA kernel launched")
print("First 10 elements of a, b:", a[:10], b[:10])
print("First 10 elements of c:", c[:10])
# Verify the result
if torch.allclose(c, a + b):
    print("Result is correct!")
else:
    print("Result is incorrect!")

from torch.utils.benchmark import Timer

# Create a Timer object to benchmark the kernel execution
t = Timer(
    stmt="lib.vec_add(a, b, c, 10000)",
    globals={"lib": lib, "a": a, "b": b, "c": c},
)

# Run the kernel multiple times and measure the time taken
print(t.timeit(1000))
print("Benchmark completed")
