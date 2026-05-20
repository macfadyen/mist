// =============================================================================
// test_comm.cpp — sanity checks for mist::local_comm_t.
//
// Runs without CUDA: `peer_copy_async` falls back to std::memcpy, allreduces
// use the same scalar/slab paths as the CUDA build. This validates the
// dispatch + collective machinery; GPU-specific paths are tested in grmhd's
// multi-GPU integration tests.
// =============================================================================

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "mist/comm.hpp"

using mist::comm_t;
using mist::local_comm_t;

static void check(bool cond, const char* msg)
{
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

// -----------------------------------------------------------------------------
// Test 1: per-rank dispatch sees the right rank.
// -----------------------------------------------------------------------------
static void test_dispatch()
{
    const int N = 4;
    local_comm_t comm(N, {0, 1, 2, 3});
    std::atomic<int> ran[N] = {};
    comm.run([&](int r, comm_t& c) {
        check(c.rank() == r, "comm.rank() matches dispatch arg");
        check(c.size() == N, "comm.size() == N");
        ran[r].fetch_add(1);
    });
    for (int r = 0; r < N; ++r)
        check(ran[r].load() == 1, "each rank ran exactly once");
}

// -----------------------------------------------------------------------------
// Test 2: scalar allreduce — min/max/sum across N ranks.
// -----------------------------------------------------------------------------
static void test_scalar_allreduce()
{
    const int N = 4;
    local_comm_t comm(N, {0, 1, 2, 3});

    // Each rank contributes (rank + 1) → values {1, 2, 3, 4}.
    // sum = 10, min = 1, max = 4.
    comm.run([&](int r, comm_t& c) {
        double local = double(r + 1);
        double sum = c.allreduce_sum(local);
        double mn  = c.allreduce_min(local);
        double mx  = c.allreduce_max(local);
        check(sum == 10.0, "allreduce_sum == 10");
        check(mn  ==  1.0, "allreduce_min == 1");
        check(mx  ==  4.0, "allreduce_max == 4");
    });
}

// -----------------------------------------------------------------------------
// Test 3: slab allreduce — elementwise sum over a length-K buffer.
// -----------------------------------------------------------------------------
static void test_slab_allreduce()
{
    const int N = 4;
    const int K = 7;
    local_comm_t comm(N, {0, 1, 2, 3});

    // Each rank's slab[i] = rank*100 + i. Expected sum across ranks at
    // index i is (0+1+2+3)*100 + 4*i = 600 + 4i.
    comm.run([&](int r, comm_t& c) {
        std::vector<double> buf(K);
        for (int i = 0; i < K; ++i) buf[i] = r * 100.0 + i;
        c.allreduce_sum_slab(buf.data(), K);
        for (int i = 0; i < K; ++i) {
            double expected = 600.0 + 4.0 * i;
            check(buf[i] == expected, "slab allreduce element matches");
        }
    });
}

// -----------------------------------------------------------------------------
// Test 4: barrier orders work across ranks.
//
// Without a barrier, rank R may finish its loop iteration K while rank R+1 is
// still on iteration K-1. With a barrier per iteration, every rank observes
// the shared counter at the same value as it enters the next iteration.
// -----------------------------------------------------------------------------
static void test_barrier()
{
    const int N = 4;
    const int ITERS = 32;
    local_comm_t comm(N, {0, 1, 2, 3});
    std::atomic<int> shared{0};

    comm.run([&](int r, comm_t& c) {
        for (int k = 0; k < ITERS; ++k) {
            int before = shared.load();
            // Rank 0 bumps the counter; everyone reads it after the barrier
            // and confirms they see the same value.
            c.barrier();
            if (r == 0) shared.fetch_add(1);
            c.barrier();
            int after = shared.load();
            check(after == before + 1, "barrier-ordered counter bump");
        }
    });
}

// -----------------------------------------------------------------------------
// Test 5: peer_copy_async — falls back to memcpy under CPU build.
// -----------------------------------------------------------------------------
static void test_peer_copy()
{
    const int N = 2;
    const int K = 16;
    local_comm_t comm(N, {0, 1});

    // Pin shared buffers in the test scope; ranks 0/1 each get a "send" and
    // "recv" array. Rank 0 fills send and copies into rank 1's recv via the
    // comm's peer_copy. Rank 1 copies into rank 0's recv. After a barrier,
    // both ranks verify they received the other's send pattern.
    std::vector<double> send[2] = {std::vector<double>(K), std::vector<double>(K)};
    std::vector<double> recv[2] = {std::vector<double>(K, -1.0), std::vector<double>(K, -1.0)};
    for (int i = 0; i < K; ++i) {
        send[0][i] = 10.0 + i;
        send[1][i] = 20.0 + i;
    }

    comm.run([&](int r, comm_t& c) {
        int other = (r == 0) ? 1 : 0;
        c.peer_copy_async(other, recv[other].data(),
                          send[r].data(), K * sizeof(double),
                          c.halo_stream());
        c.barrier();
        // CPU fallback: peer_copy_async is synchronous, no stream sync needed.
        for (int i = 0; i < K; ++i) {
            double expected = (r == 0) ? (20.0 + i) : (10.0 + i);
            check(recv[r][i] == expected, "peer_copy round-trip");
        }
    });
}

// -----------------------------------------------------------------------------
// Test 6: neighbor_prev / neighbor_next wrap around (periodic).
// -----------------------------------------------------------------------------
static void test_neighbors()
{
    const int N = 4;
    local_comm_t comm(N, {0, 1, 2, 3});
    comm.run([&](int r, comm_t& c) {
        check(c.neighbor_next() == (r + 1) % N, "neighbor_next wraps");
        check(c.neighbor_prev() == (r - 1 + N) % N, "neighbor_prev wraps");
    });
}

int main()
{
    test_dispatch();
    std::printf("ok dispatch\n");
    test_scalar_allreduce();
    std::printf("ok scalar_allreduce\n");
    test_slab_allreduce();
    std::printf("ok slab_allreduce\n");
    test_barrier();
    std::printf("ok barrier\n");
    test_peer_copy();
    std::printf("ok peer_copy\n");
    test_neighbors();
    std::printf("ok neighbors\n");
    std::printf("all tests passed\n");
    return 0;
}
