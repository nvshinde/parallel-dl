#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <iostream>
#include <cmath>

__global__ void softmax_naive_kernel(const float* logits, float* y, int rows, int cols) {
    // Each thread computes exponentials, sum of exps for each row

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < rows) {       
        const float* current_row = logits + idx*cols;
        float* output_row = y + idx*cols;
        
        // row max
        float maxval = current_row[0];  // first element in the row
        for (int c = 1; c < cols; ++c) {
            if (current_row[c] > maxval) {
                maxval = current_row[c];
            }
        }

        // denominator
        double sum_of_exps = 0.f;
        for (int c = 0; c < cols; ++c) {
            output_row[c] = expf(current_row[c] - maxval);
            sum_of_exps += output_row[c];
        }

        // output
        for (int c = 0; c <cols; ++c) {
            output_row[c] = output_row[c] / (float)sum_of_exps;
        }
    }
}

__global__ void softmax_reduction_kernel(const float* logits, float* y, int rows, int cols) {
    extern __shared__ float sm[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    int T = blockDim.x;

    const float* current_row = logits + row*cols;   // start of the current row

    float maxval = -INFINITY;

    // get max value in strides, memory coalesced access from global mem.
    // thread coarsening
    for (int i=tid; i<cols; i+=T) {
        if (current_row[i] > maxval) {
            maxval = current_row[i];
        }
    }

    sm[tid] = maxval;

    // strided reduction in shared mem, thread divergence unavoidable, no bank conflicts
    for (int stride = T/2; stride > 0; stride /= 2) {
        __syncthreads();
        if (tid < stride) {
            if (sm[tid] < sm[tid+stride]) {
                sm[tid] = sm[tid+stride];
            }
        }
    }

    __syncthreads();

    maxval = sm[0];     // the first value is the max;

    // exponents
    float* output_row = y + row*cols;

    // reverse stride, write to global mem
    for (int i=tid; i<cols; i+=T) {
        output_row[i] = expf(current_row[i] - maxval);
    }

    __syncthreads();

    // take sum of all exponents of the row
    float sumval = 0.0f;
    for (int i=tid; i<cols; i += T) {
        sumval +=  output_row[i];
    }

    sm[tid] = sumval;

    for (int stride = T/2; stride > 0; stride /= 2) {
        __syncthreads();
        if (tid < stride) {
            sm[tid] = sm[tid] + sm[tid + stride];
        }
    }
    __syncthreads();

    // write back to all threads
    float expsumval = sm[0];

    for (int i=tid; i<cols; i+=T) {
        output_row[i] = output_row[i] / expsumval;
    }
}

__global__ void softmax_warp_reduction_kernel(const float* logits, float* y, int rows, int cols) {
    extern __shared__ float sm[];

    int idx = blockIdx.x;
    int tid = threadIdx.x;

    int warpId = threadIdx.x / 32;      
    int laneId = threadIdx.x % 32;      // threads in a warp are lanes

    int num_warps_block = blockDim.x / 32;

    const float* r = logits + idx*cols;     // some row

    float maxval = -INFINITY;
    // maxval by thread coarsening
    for (int i=tid; i<cols; i+= blockDim.x) {
        maxval = fmaxf(maxval, r[i]);   
    }

    // warp reductions
    for (int offset=16; offset > 0; offset /= 2) {
        maxval = fmaxf(maxval, __shfl_down_sync(0xFFFFFFFF, maxval, offset));
    }

    // 0th thread of each warp
    if (laneId == 0)
        sm[warpId] = maxval;

    __syncthreads();

    // reduce across warps of a block in shared mem.
    if (tid == 0) {
        float val = sm[tid];
        for (int i=1; i<num_warps_block; ++i) {
            val = fmaxf(val, sm[i]);
        }
        sm[tid] = val;
    }

    __syncthreads();

    float offset = sm[0];       // this is the max val; broadcast

    // exponential
    for (int i=tid; i<cols; i+=blockDim.x) {
        y[idx*cols + i] = expf(r[i] - offset);
    }

    // compute exp(x-maxval)
    // compute sum of exps
    r = y + idx*cols;
    float sum_of_exps = 0.0f;
    for (int i=tid; i<cols; i+=blockDim.x) {
        sum_of_exps += r[i];
    }

    // warp reductions
    for (int offset = 16; offset > 0; offset /= 2) {
        float tmp = __shfl_down_sync(0xFFFFFFFF, sum_of_exps, offset);
        sum_of_exps += tmp;

    }

    if (laneId == 0) 
        sm[warpId] = sum_of_exps;
    
    __syncthreads();

    // reduce across warps of a block in shared mem
    if (tid == 0) {
        float val = sm[tid];
        for (int i=1; i<num_warps_block; ++i) {
            val += sm[i];
        }
        sm[tid] = val;
    }

    __syncthreads();

    float sum = sm[0];

    // division
    for(int i=tid; i<cols; i+=blockDim.x) {
        y[idx*cols+i] = r[i] / sum;
    }
}

__global__ void softmax_unrolled_kernel(const float* logits, float* y, int rows, int cols) {
    extern __shared__ float sm[];

    int idx = blockIdx.x;
    int tid = threadIdx.x;

    int warpId = threadIdx.x / 32;      
    int laneId = threadIdx.x % 32;      // threads in a warp are lanes

    int num_warps_block = blockDim.x/ 32;

    const float* r = logits + idx*cols;     // some row

    float maxval = -INFINITY;
    // maxval by thread coarsening
#pragma unroll 8
    for (int i=tid; i<cols; i+= blockDim.x) {
        maxval = fmaxf(maxval, r[i]);   
    }

    // warp reductions
    // for (int offset=16; offset > 0; offset /= 2) {
    //     maxval = fmaxf(maxval, __shfl_down_sync(0xFFFFFFFF, maxval, offset));
    // }

    maxval = fmaxf(maxval, __shfl_down_sync(__activemask(), maxval, 16));
    maxval = fmaxf(maxval, __shfl_down_sync(__activemask(), maxval, 8));
    maxval = fmaxf(maxval, __shfl_down_sync(__activemask(), maxval, 4));
    maxval = fmaxf(maxval, __shfl_down_sync(__activemask(), maxval, 2));
    maxval = fmaxf(maxval, __shfl_down_sync(__activemask(), maxval, 1));

    // 0th thread of each warp
    if (laneId == 0)
        sm[warpId] = maxval;

    __syncthreads();

    // reduce across warps of a block in shared mem.
    if (tid == 0) {
        float val = sm[tid];
#pragma unroll 8
        for (int i=1; i<num_warps_block; ++i) {
            val = fmaxf(val, sm[i]);
        }
        sm[tid] = val;
    }

    __syncthreads();

    float offset = sm[0];       // this is the max val; broadcast

    // exponential
#pragma unroll 8
    for (int i=tid; i<cols; i+=blockDim.x) {
        y[idx*cols + i] = expf(r[i] - offset);
    }

    // compute exp(x-maxval)
    // compute sum of exps
    r = y + idx*cols;
    float sum_of_exps = 0.0f;

#pragma unroll 8
    for (int i=tid; i<cols; i+=blockDim.x) {
        sum_of_exps += r[i];
    }

    // warp reductions
    // for (int offset = 16; offset > 0; offset /= 2) {
    //     float tmp = __shfl_down_sync(0xFFFFFFFF, sum_of_exps, offset);
    //     sum_of_exps += tmp;
    // }
    
    sum_of_exps += __shfl_down_sync(__activemask(), sum_of_exps, 16);
    sum_of_exps += __shfl_down_sync(__activemask(), sum_of_exps, 8);
    sum_of_exps += __shfl_down_sync(__activemask(), sum_of_exps, 4);
    sum_of_exps += __shfl_down_sync(__activemask(), sum_of_exps, 2);
    sum_of_exps += __shfl_down_sync(__activemask(), sum_of_exps, 1);

    if (laneId == 0) 
        sm[warpId] = sum_of_exps;
    
    __syncthreads();

    // reduce across warps of a block in shared mem
    if (tid == 0) {
        float val = sm[tid];
#pragma unroll 8
        for (int i=1; i<num_warps_block; ++i) {
            val += sm[i];
        }
        sm[tid] = val;
    }

    __syncthreads();

    float sum = sm[0];

    // division
#pragma unroll 8
    for(int i=tid; i<cols; i+=blockDim.x) {
        y[idx*cols+i] = r[i] / sum;
    }
}


void softmax_naive_cu(const torch::Tensor &logits, torch::Tensor &y) {
    int rows = logits.size(0);
    int cols = logits.size(1);
    
    int threads = 1024; // one thread acts on one col
    int blocks_per_row = (cols + threads - 1) / threads;    //ceil div    
    softmax_naive_kernel<<<blocks_per_row, threads>>>(logits.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
}

void softmax_reduction_cu(const torch::Tensor &logits, torch::Tensor &y) {
    int rows = logits.size(0);
    int cols = logits.size(1);
    
    int threads = 1024;
    int blocks = rows;
    
    size_t sm_size = threads * sizeof(float);
    
    softmax_reduction_kernel<<<blocks, threads, sm_size>>>(logits.data_ptr<float>(),  y.data_ptr<float>(), rows, cols);
}

void softmax_warp_reduction_cu(const torch::Tensor &logits, torch::Tensor &y) {
    int rows = logits.size(0);
    int cols = logits.size(1);

    int threads = 1024;
    int blocks = rows;

    size_t sm_size = threads / 32 * sizeof(float);  // For every warp, use a variable to store maxval and sumval
    softmax_warp_reduction_kernel<<<blocks, threads, sm_size>>>(logits.data_ptr<float>(), y.data_ptr<float>(), rows, cols);
}

void softmax_unrolled_cu(const torch::Tensor &logits, torch::Tensor &y) {
    int rows = logits.size(0);
    int cols = logits.size(1);

    int threads = 1024;
    int blocks = rows;
    
    size_t sm_size = threads / 32 * sizeof(float);

    softmax_unrolled_kernel<<<blocks, threads, sm_size>>>(logits.data_ptr<float>(),  y.data_ptr<float>(), rows, cols);
}
