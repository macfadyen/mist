#pragma once

// =============================================================================
// mist/comm.hpp — rank-abstracted topology and collectives for multi-GPU /
// multi-process simulations.
//
// One rank == one logical worker. A `comm_t` is the substrate: it knows the
// rank count and Cartesian neighborhood, owns per-rank CUDA streams (when
// CUDA is enabled), and exposes the collectives every solver needs:
//
//   - allreduce_{min,max,sum}(local)        scalar
//   - allreduce_sum_slab(buf, n)            elementwise on a length-n buffer
//   - barrier()                             rendezvous
//   - peer_copy_async(dst, src, bytes, s)   point-to-point device copy
//
// Two implementations are anticipated:
//
//   - local_comm_t (this file): single-process, one host thread per GPU,
//                               P2P over NVLink/PCIe between threads' devices,
//                               barrier via std::barrier.
//   - mpi_comm_t   (later):     one process per rank, collectives via MPI,
//                               peer copies via MPI_Sendrecv (CUDA-aware or
//                               staged through host).
//
// Both satisfy the abstract `comm_t` interface, so code above the comm layer
// is unchanged when MPI lands.
//
// MPI-cleanliness convention: callbacks receive `(rank, comm)` for convenience,
// but the comm's collective methods do NOT take a rank parameter. Each rank's
// thread sets a thread_local rank on entry; under MPI, the process IS the
// rank and the same API has zero thread-local lookup cost.
// =============================================================================

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace mist {

// Opaque stream handle. Reinterpreted as cudaStream_t in CUDA builds; under
// CPU-only builds it's a tagged null pointer (no streams, all ops synchronous).
using stream_t = void*;

// =============================================================================
// Abstract comm interface
// =============================================================================
//
// All methods (except `size()` and `device_id()`) are called from the per-rank
// thread context. The rank is implicit — `local_comm_t` recovers it via a
// thread_local set in its dispatcher; `mpi_comm_t` recovers it from the MPI
// process rank.
struct comm_t {
    virtual ~comm_t() = default;

    // Topology.
    virtual int size() const = 0;
    virtual int rank() const = 0;
    virtual int device_id(int rank) const = 0;

    // Cartesian-1D neighbors (periodic). Higher-dim topologies can be added
    // later as separate methods (neighbor_phi_prev(), neighbor_r_prev(), ...).
    virtual int neighbor_prev() const = 0;
    virtual int neighbor_next() const = 0;

    // Per-rank streams. Returned as opaque void*; cast to cudaStream_t in
    // CUDA code. Each rank has one compute stream (kernels) and one halo
    // stream (peer copies) so the two can overlap.
    virtual stream_t compute_stream() const = 0;
    virtual stream_t halo_stream() const = 0;

    // Collectives. All ranks must call in the same order.
    virtual double allreduce_min(double local) = 0;
    virtual double allreduce_max(double local) = 0;
    virtual double allreduce_sum(double local) = 0;

    // Elementwise sum across ranks on a contiguous device buffer.
    // `d_buf` is on the calling rank's device. After the call, every rank's
    // buffer holds the elementwise sum across all ranks.
    virtual void allreduce_sum_slab(double* d_buf, std::size_t n) = 0;

    virtual void barrier() = 0;

    // Point-to-point device copy. Asynchronous on `stream` (caller syncs).
    // dst is on rank `dst_rank`'s device, src is on the calling rank's device.
    // Implementations enable P2P at construction so cudaMemcpyPeerAsync works
    // without per-call setup.
    virtual void peer_copy_async(int dst_rank, void* dst,
                                 const void* src, std::size_t bytes,
                                 stream_t stream) = 0;

    // Dispatch fn(rank, comm) to every rank. Blocks until all ranks return.
    // The body may call any of the collective methods above.
    virtual void run(std::function<void(int, comm_t&)> fn) = 0;
};

// =============================================================================
// local_comm_t — single-process, one host thread per GPU
// =============================================================================

class local_comm_t : public comm_t {
public:
    // Construct with N ranks pinned to the given CUDA device IDs.
    // `device_ids.size()` must equal `n_ranks`. Under CPU-only builds the
    // device IDs are recorded but unused.
    explicit local_comm_t(int n_ranks, std::vector<int> device_ids)
        : n_(n_ranks),
          device_ids_(std::move(device_ids)),
          scalar_partials_((std::size_t)n_ranks, 0.0),
          slab_n_(0),
          start_barrier_(n_ranks + 1),  // +1 for dispatcher thread
          done_barrier_(n_ranks + 1),
          coll_barrier_(n_ranks)
    {
        if ((int)device_ids_.size() != n_)
            throw std::invalid_argument("local_comm_t: device_ids size mismatch");

#ifdef __CUDACC__
        compute_streams_.resize(n_, nullptr);
        halo_streams_.resize(n_, nullptr);
#endif

        // Spawn per-rank worker threads. Each thread:
        //   1. cudaSetDevice once.
        //   2. enable P2P access to all other ranks' devices.
        //   3. create its compute + halo streams.
        //   4. loop: wait on start_barrier_, run task_, signal done_barrier_.
        // The dispatcher thread is the caller of `run()`; it's the +1 in the
        // barrier counts.
        threads_.reserve(n_);
        for (int r = 0; r < n_; ++r) {
            threads_.emplace_back([this, r] { worker_loop(r); });
        }

        // Wait for all workers to finish their one-time CUDA setup before
        // returning from the constructor. Workers atomically increment
        // init_done_count_; we wait via std::atomic::wait until it reaches n_.
        while (true) {
            int v = init_done_count_.load(std::memory_order_acquire);
            if (v >= n_) break;
            init_done_count_.wait(v, std::memory_order_acquire);
        }
    }

    ~local_comm_t() override
    {
        stop_ = true;
        // Wake the workers so they can observe stop_ and exit.
        start_barrier_.arrive_and_wait();
        done_barrier_.arrive_and_wait();
        for (auto& t : threads_) t.join();

#ifdef __CUDACC__
        for (int r = 0; r < n_; ++r) {
            cudaSetDevice(device_ids_[r]);
            if (compute_streams_[r]) cudaStreamDestroy((cudaStream_t)compute_streams_[r]);
            if (halo_streams_[r])    cudaStreamDestroy((cudaStream_t)halo_streams_[r]);
        }
#endif
    }

    // ---- topology ----
    int size() const override { return n_; }
    int rank() const override { return current_rank_(); }
    int device_id(int r) const override { return device_ids_.at(r); }
    int neighbor_prev() const override { int r = rank(); return (r - 1 + n_) % n_; }
    int neighbor_next() const override { int r = rank(); return (r + 1)      % n_; }

    stream_t compute_stream() const override {
#ifdef __CUDACC__
        return compute_streams_[rank()];
#else
        return nullptr;
#endif
    }
    stream_t halo_stream() const override {
#ifdef __CUDACC__
        return halo_streams_[rank()];
#else
        return nullptr;
#endif
    }

    // ---- collectives ----
    //
    // Scalar reductions use two phases gated by a barrier: each rank writes
    // its local value into a shared array, all ranks rendezvous, then every
    // rank computes the reduction independently from the shared array. The
    // second pass costs ~n_ multiply-adds per rank — negligible for n ≤ 8.
    double allreduce_min(double local) override
    {
        scalar_partials_[rank()] = local;
        coll_barrier_.arrive_and_wait();
        double r = scalar_partials_[0];
        for (int i = 1; i < n_; ++i) r = std::min(r, scalar_partials_[i]);
        coll_barrier_.arrive_and_wait();  // ensure no rank starts the next collective before all have read
        return r;
    }
    double allreduce_max(double local) override
    {
        scalar_partials_[rank()] = local;
        coll_barrier_.arrive_and_wait();
        double r = scalar_partials_[0];
        for (int i = 1; i < n_; ++i) r = std::max(r, scalar_partials_[i]);
        coll_barrier_.arrive_and_wait();
        return r;
    }
    double allreduce_sum(double local) override
    {
        scalar_partials_[rank()] = local;
        coll_barrier_.arrive_and_wait();
        double r = 0.0;
        for (int i = 0; i < n_; ++i) r += scalar_partials_[i];
        coll_barrier_.arrive_and_wait();
        return r;
    }

    // Slab allreduce: each rank contributes a length-n device buffer; result
    // is the elementwise sum, deposited back into each rank's buffer.
    //
    // Strategy: stage each rank's buffer to a per-rank host shadow (via
    // cudaMemcpy under CUDA, std::memcpy under CPU); rank 0 sums all shadows
    // into a result buffer; rank 0 broadcasts to all rank shadows; each rank
    // copies its shadow back to device. This is O(n_ * n) work but trivial
    // for the polar-average use case (n ~ N1 * NPRIMS * 2_poles, n_ ≤ 8).
    //
    // A device-side P2P tree-sum would be faster; defer until measured.
    void allreduce_sum_slab(double* d_buf, std::size_t n) override
    {
        // Phase 0: rank 0 allocates the shared host scratch on the first call
        // (or when n changes). Guarded so only rank 0 touches the resize.
        if (rank() == 0) {
            if (slab_n_ != n) {
                slab_host_.assign((std::size_t)n_ * n, 0.0);
                slab_result_.assign(n, 0.0);
                slab_n_ = n;
            }
        }
        coll_barrier_.arrive_and_wait();

        // Phase 1: every rank copies its device buffer into its shadow row.
        copy_dev_to_host_(slab_host_.data() + rank() * n, d_buf, n);
        coll_barrier_.arrive_and_wait();

        // Phase 2: rank 0 sums shadows into slab_result_.
        if (rank() == 0) {
            std::fill(slab_result_.begin(), slab_result_.end(), 0.0);
            for (int r = 0; r < n_; ++r) {
                const double* src = slab_host_.data() + r * n;
                for (std::size_t i = 0; i < n; ++i) slab_result_[i] += src[i];
            }
        }
        coll_barrier_.arrive_and_wait();

        // Phase 3: every rank copies the result back to its device buffer.
        copy_host_to_dev_(d_buf, slab_result_.data(), n);
        coll_barrier_.arrive_and_wait();
    }

    void barrier() override
    {
        coll_barrier_.arrive_and_wait();
    }

    void peer_copy_async(int dst_rank, void* dst,
                         const void* src, std::size_t bytes,
                         stream_t stream) override
    {
#ifdef __CUDACC__
        int src_dev = device_ids_[rank()];
        int dst_dev = device_ids_[dst_rank];
        cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes,
                            (cudaStream_t)stream);
#else
        (void)dst_rank; (void)stream;
        std::memcpy(dst, src, bytes);
#endif
    }

    void run(std::function<void(int, comm_t&)> fn) override
    {
        task_ = std::move(fn);
        start_barrier_.arrive_and_wait();
        done_barrier_.arrive_and_wait();
        task_ = nullptr;
    }

private:
    // Each worker thread runs this loop for its lifetime.
    void worker_loop(int r)
    {
        // ---- one-time per-thread setup ----
        thread_local_rank_() = r;
#ifdef __CUDACC__
        cudaSetDevice(device_ids_[r]);
        cudaStream_t cs, hs;
        cudaStreamCreate(&cs);
        cudaStreamCreate(&hs);
        compute_streams_[r] = cs;
        halo_streams_[r]    = hs;
        // Enable P2P access from this rank's device to every other rank's
        // device. Idempotent across threads; CUDA returns "already enabled"
        // which we treat as success.
        for (int other = 0; other < n_; ++other) {
            if (other == r) continue;
            int can = 0;
            cudaDeviceCanAccessPeer(&can, device_ids_[r], device_ids_[other]);
            if (can) {
                cudaError_t e = cudaDeviceEnablePeerAccess(device_ids_[other], 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    // Non-fatal: peer copies will fall through to staged
                    // copies via the runtime; we just lose performance.
                    cudaGetLastError();  // clear the error
                }
            }
        }
#endif
        // Signal "init done": each worker increments and notifies. The
        // constructor waits on init_done_count_ via std::atomic::wait until
        // every worker has reported. A counter + notify_all (rather than a
        // dedicated barrier) keeps the constructor out of every subsequent
        // rendezvous.
        init_done_count_.fetch_add(1, std::memory_order_release);
        init_done_count_.notify_all();

        // ---- main dispatch loop ----
        while (true) {
            start_barrier_.arrive_and_wait();
            if (stop_) {
                done_barrier_.arrive_and_wait();
                return;
            }
            try {
                task_(r, *this);
            } catch (...) {
                // Swallow per-rank exceptions for now; a real implementation
                // would propagate to the dispatcher. v1 expects clean code paths.
            }
            done_barrier_.arrive_and_wait();
        }
    }

#ifdef __CUDACC__
    void copy_dev_to_host_(double* dst, const double* src, std::size_t n)
    {
        cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToHost);
    }
    void copy_host_to_dev_(double* dst, const double* src, std::size_t n)
    {
        cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyHostToDevice);
    }
#else
    void copy_dev_to_host_(double* dst, const double* src, std::size_t n)
    {
        std::memcpy(dst, src, n * sizeof(double));
    }
    void copy_host_to_dev_(double* dst, const double* src, std::size_t n)
    {
        std::memcpy(dst, src, n * sizeof(double));
    }
#endif

    // Per-thread rank lookup. A function-local thread_local so the symbol
    // doesn't leak from the header.
    static int& thread_local_rank_()
    {
        thread_local int r = -1;
        return r;
    }
    int current_rank_() const { return thread_local_rank_(); }

    // ---- members ----
    int n_;
    std::vector<int> device_ids_;
    std::vector<std::thread> threads_;

    // Scalar reduction scratch (one slot per rank).
    std::vector<double> scalar_partials_;

    // Slab reduction scratch (lazy-allocated on first allreduce_sum_slab).
    std::vector<double> slab_host_;     // n_ * slab_n_ row-major shadows
    std::vector<double> slab_result_;   // length slab_n_
    std::size_t slab_n_;

    // Dispatcher rendezvous + per-collective rendezvous.
    // start_barrier_ / done_barrier_ have width n_ + 1 (workers + dispatcher).
    // coll_barrier_ has width n_ (workers only).
    std::barrier<> start_barrier_;
    std::barrier<> done_barrier_;
    std::barrier<> coll_barrier_;

    // One-time init counter: workers fetch_add+notify_all; constructor waits
    // until the value reaches n_ via std::atomic::wait.
    std::atomic<int> init_done_count_{0};

    std::atomic<bool> stop_{false};
    std::function<void(int, comm_t&)> task_;

#ifdef __CUDACC__
    std::vector<stream_t> compute_streams_;
    std::vector<stream_t> halo_streams_;
#endif
};

} // namespace mist
