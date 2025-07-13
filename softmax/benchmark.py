import numpy as np
import torch
import time
from torch.utils.cpp_extension import load

torch.set_default_device('cuda')

def file_write(cpu_timings, np_timings, torch_timings, cuda_timings, min_pow, max_pow):
    """Write to file"""

    impls = [cpu_timings, np_timings, torch_timings, cuda_timings]
    
    with open('exec_time.dat', 'w') as f:
        f.write(f"power, cpu, np, torch, naive, reduction, warpreduce, loop_unrolled\n")
        # for p in range(1, 6):
        #     f.write(f"{p}, {np_timings[p-1]}, {torch_timings[p-1]}, {cuda_timings[0][p-1]}, {cuda_timings[1][p-1]}, {cuda_timings[2][p-1]}, {cuda_timings[3][p-1]}\n")
        for p in range(min_pow, max_pow):
            f.write(f"{p}, {cpu_timings[p-1]:.9f}, {np_timings[p-1]:.9f}, {torch_timings[p-1]:.9f}, {cuda_timings[0][p-1]:.9f}, {cuda_timings[1][p-1]:.9f}, {cuda_timings[2][p-1]:.9f}\n")

def softmax_np(logits):
    e_logits = np.exp(logits-np.max(logits, axis=-1, keepdims=True))
    return e_logits / np.sum(e_logits, axis=-1, keepdims=True)

def time_np_softmax(logits, x):
    """Time softmax_np"""
    logits_np = logits.cpu().numpy()
    _ = softmax_np(logits_np)

    start = time.perf_counter()
    y_np = softmax_np(logits_np)
    end = time.perf_counter()

    exec_time = end - start
    return y_np, exec_time

def softmax_torch(logits):
    y = torch.softmax(logits, dim=-1)
    return y

def time_torch_softmax(logits, x):
    """Time softmax_torch"""
    # warm up gpu
    _ = torch.nn.functional.softmax(logits, dim=-1)

    torch.cuda.synchronize()
    start = time.perf_counter()
    y_torch = softmax_torch(logits)
    torch.cuda.synchronize()
    end = time.perf_counter()

    exec_time = end - start
    return y_torch, exec_time    

def softmax_cpu(logits):
    out = np.zeros_like(logits)
    rows = out.shape[0]
    cols = out.shape[1]

    for r in range(0, rows):
        # take exp
        maxval = -np.inf

        for c in range(0, cols):
            if logits[r, c] > maxval:
                maxval = logits[r, c]

        row_sum = 0
        for c in range(0, cols):
            out[r, c] = np.exp(logits[r, c] - maxval)
            row_sum = row_sum + out[r, c]

        norm = 1/row_sum
        for c in range(0, cols):
            out[r, c] = out[r, c]*norm

    return out

def time_cpu_softmax(logits, x):
    """Time cpu softmax"""
    logits_cpu = logits.cpu().numpy()

    start = time.perf_counter()
    y_cpu = softmax_cpu(logits_cpu)
    end = time.perf_counter()

    exec_time = end - start
    return y_cpu, exec_time

cuda_kernel_mod = load(
    name="cuda_kernel_mod",
    sources=["_softmax_binding_.cpp", "softmax_kernels.cu"],
    verbose=True,
    extra_cuda_cflags=["-gencode=arch=compute_89,code=compute_89", "-gencode=arch=compute_89,code=sm_89"],     # 75 for older
)

def time_cuda_softmax(kernel, logits, x):
    # TODO:
    """Time custom cuda softmax implementation"""

    # warmup
    _ = torch.nn.functional.softmax(logits, dim=-1)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    start = time.perf_counter()
    if kernel == "naive":
        y_cuda = cuda_kernel_mod.softmax_naive(logits)
    elif kernel == "reduction":
        y_cuda = cuda_kernel_mod.softmax_reduction(logits)
    elif kernel == "warp_reduction":
        y_cuda = cuda_kernel_mod.softmax_warp_reduction(logits)
    elif kernel == "loop_unrolled":
        y_cuda = cuda_kernel_mod.softmax_unrolled(logits)
    else:
        print("Unknown kernel: ", kernel)
        exit(1)

    torch.cuda.synchronize()
    end = time.perf_counter()

    exec_time = end - start
    return y_cuda, exec_time

if __name__ == "__main__":
    
    # mykernels = ["loop_unrolled"]
    mykernels = ["naive", "reduction", "warp_reduction", "loop_unrolled"]
    
    cpu_timings = []                            # naive CPU
    np_timings = []                             # numpy CPU softmax
    torch_timings = []                          # running timings for PyTorch
    cuda_timings = [[] for i in range(4)]       # running timings for 4 kernels

    min_pow = 1
    max_pow = 22
    for p in range(min_pow, max_pow):      # p is power
        # print(f"Power {p}\n")
        torch.cuda.synchronize()
        logits = torch.rand(128, 2**p, device="cuda")     # 1000 samples with 1ep classes
        # print("Allocated: ", torch.cuda.memory_allocated()/1024**2, "MB")
        # print("Reserved: ", torch.cuda.memory_reserved()/1024**2, "MB")
        
        # torch execution
        y_torch, torch_time = time_torch_softmax(logits, p)
        torch_timings.append(torch_time)

        # numpy execution
        y_np, np_time = time_np_softmax(logits, p)
        assert torch.allclose(y_torch.cpu(), torch.from_numpy(y_np))
        np_timings.append(np_time)

        # naive CPU
        y_cpu, cpu_time = time_cpu_softmax(logits, p)
        assert torch.allclose(y_torch.cpu(), torch.from_numpy(y_np))
        cpu_timings.append(cpu_time)
        del y_np
        del y_cpu

        # custom cuda executions for all kernels
        print("Calling custom kernel with power: ", p)
        for i, kernel in enumerate(mykernels):
            # print(kernel)
            y_kernel, mytime = time_cuda_softmax(kernel, logits, p)
            torch.cuda.synchronize()
            assert torch.allclose(y_torch, y_kernel)

            cuda_timings[i].append(mytime)
            # print(torch.cuda.memory_summary())
            del y_kernel
        
        # time.sleep(5)
        torch.cuda.synchronize()
        del logits, y_torch,
        torch.cuda.empty_cache()


    # output data
    file_write(cpu_timings, np_timings, torch_timings, cuda_timings, min_pow, max_pow)

