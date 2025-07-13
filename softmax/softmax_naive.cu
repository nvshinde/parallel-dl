#include <stdio.h>
#include <cuda.h>
#include <vector>
#include <fstream>
#include <cstring>
#include <iostream>

__global__ void row_max_kernel() {

}

__global__ void row_exp_kernel() {

}

__global__ void softmax(int samples, int classes, float* d_logits, float* d_output) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < samples && col < classes) {
        // compute row max
        float maxval = d_logits[row*classes];  // first element in the row
        for (int i = 1; i < classes; ++i) {
            maxval = fmaxf(maxval, d_logits[row*classes + i]);
        }

        // compute denominator
        float sum_of_exps = 0.f;
        for (int i = 0; i < classes; ++i) {
            sum_of_exps += expf(d_logits[row*classes + i] - maxval);
        }

        // compute softmax
        d_output[row*classes + col] = expf(d_logits[row*classes + col] - maxval) / sum_of_exps;
    }
}


int main() {
    int samples = 20;
    int classes = 5;

    std::vector<float> logits(samples*classes);     // flattened
    std::vector<char> buffer(samples*classes*sizeof(float));

    std::ifstream f("../datasets/data/random-logits.bin", std::ios::binary);
    f.read(buffer.data(), buffer.size());
    f.close();
    std::memcpy(logits.data(), buffer.data(), buffer.size());

    // Move logits to device
    float *d_logits;
    cudaMalloc(&d_logits, samples*classes*sizeof(float));
    cudaMemcpy(d_logits, logits.data(), samples*classes*sizeof(float), cudaMemcpyHostToDevice);
    
    float *d_output;
    cudaMalloc(&d_output, samples*classes*sizeof(float));

    dim3 blockDim(5, 4);
    dim3 gridDim((classes + blockDim.x - 1) / blockDim.x,
                (samples + blockDim.y - 1) / blockDim.y);

    softmax<<<gridDim, blockDim>>>(samples, classes, d_logits, d_output);
    
    cudaDeviceSynchronize();

    cudaMemcpy(logits.data(), d_output, samples*classes*sizeof(float), cudaMemcpyDeviceToHost);

    for (int i=0; i<samples; ++i) {
        for (int j=0; j<classes; ++j) {
            std::cout << logits[i*classes + j] << " ";
        } std::cout << "\n";
    }

    cudaFree(d_logits);
    cudaFree(d_output);
}
