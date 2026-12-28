// Exercise the ROCm INT8 mailbox with a sub-quantum value and a group maximum.
#include "core/arena.h"
#include "ninfer/ops/allreduce.h"

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    using namespace ninfer;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) { return 77; }

    ExecutionContext ec({0, 1});
    ops::PeerEvents events(ec);
    // 513 groups exercises the tail. The larger call crosses a 2 MiB slot.
    for (int groups : {513, 53248}) {
        const int n = 64 * groups;
        const auto bytes = n * sizeof(std::uint16_t);
        std::array<DeviceBuffer, 2> data, scratch;
        std::array<Tensor, 2> input, staging;
        std::array<std::vector<std::uint16_t>, 2> host;
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            data[r] = DeviceBuffer(bytes);
            scratch[r] = DeviceBuffer(bytes);
            input[r] = Tensor(data[r].p, DType::BF16, {n});
            staging[r] = Tensor(scratch[r].p, DType::BF16, {n});
            host[r].assign(n, 0x3f80); // 1.0
            for (int i = 0; i < n; i += 64) {
                host[r][i] = r == 0 ? 0x3b00 : 0; // 1/512 quantizes to zero
                host[r][i + 1] = r == 1 ? 0xbb00 : 0;
            }
            CUDA_CHECK(cudaMemcpyAsync(data[r].p, host[r].data(), bytes, cudaMemcpyHostToDevice,
                                       ec.dev[r]->stream));
        }
        ops::allreduce_sum(input, staging, ec, events);
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            ec.dev[r]->synchronize();
        }
        events.check_mailbox();
        for (int r = 0; r < 2; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            data[r].copy_to_host(host[r].data(), bytes);
            for (int i = 0; i < n; ++i) {
                if (host[r][i] != (i % 64 < 2 ? 0 : 0x4000)) {
                    std::cerr << "Incorrect reduction at rank " << r << ", index " << i << '\n';
                    return 1;
                }
            }
            data[r] = DeviceBuffer{};
            scratch[r] = DeviceBuffer{};
        }
    }
}
