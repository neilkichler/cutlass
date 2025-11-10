#include <cassert>
#include <cstdio>
#include <cstdlib>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <cute/tensor.hpp>

#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/helper_cuda.hpp"
#include "cutlass/util/print_error.hpp"

#define DEBUG 0

template <class ProblemShape, class CtaTiler,
          class TA, class AStride, class ASmemLayout, class AThreadLayout,
          class TB, class BStride, class BSmemLayout, class BThreadLayout,
          class TC, class CStride, class CSmemLayout, class CThreadLayout,
          class Alpha, class Beta>
__global__ static
__launch_bounds__(decltype(size(CThreadLayout{}))::value)
void
gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
            TA const* A, AStride dA, ASmemLayout sA_layout, AThreadLayout tA,
            TB const* B, BStride dB, BSmemLayout sB_layout, BThreadLayout tB,
            TC      * C, CStride dC, CSmemLayout          , CThreadLayout tC,
            Alpha alpha, Beta beta)
{
  using namespace cute;

  // Preconditions
  CUTE_STATIC_ASSERT_V(rank(shape_MNK) == Int<3>{});                   // (M, N, K)
  CUTE_STATIC_ASSERT_V(rank(cta_tiler) == Int<3>{});                   // (BLK_M, BLK_N, BLK_K)

    // check that the thread layout is known at compile time (static)
  static_assert(is_static<AThreadLayout>::value);
  static_assert(is_static<BThreadLayout>::value);
  static_assert(is_static<CThreadLayout>::value);
    
  CUTE_STATIC_ASSERT_V(size(tA) == size(tB));                          // NumThreads
  CUTE_STATIC_ASSERT_V(size(tC) == size(tA));                          // NumThreads

    // here we check that a shared blocked is a multiple of the number of threads (in each dimension)
  CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<0>(tA) == Int<0>{});  // BLK_M / THR_M
  CUTE_STATIC_ASSERT_V(size<2>(cta_tiler) % size<1>(tA) == Int<0>{});  // BLK_K / THR_K
  CUTE_STATIC_ASSERT_V(size<1>(cta_tiler) % size<0>(tB) == Int<0>{});  // BLK_N / THR_N
  CUTE_STATIC_ASSERT_V(size<2>(cta_tiler) % size<1>(tB) == Int<0>{});  // BLK_K / THR_K
  CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<0>(tC) == Int<0>{});  // BLK_M / THR_M
  CUTE_STATIC_ASSERT_V(size<1>(cta_tiler) % size<1>(tC) == Int<0>{});  // BLK_N / THR_N

    // check that the shared-memory layout is known at compile time (static)
  static_assert(is_static<ASmemLayout>::value);
  static_assert(is_static<BSmemLayout>::value);
  static_assert(is_static<CSmemLayout>::value);


    // sanity check that the individual shared memory layouts of the matrices
    // make sense and match the CTA tiling
  CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler));  // BLK_M
  CUTE_STATIC_ASSERT_V(size<0>(CSmemLayout{}) == size<0>(cta_tiler));  // BLK_M
  CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<1>(cta_tiler));  // BLK_N
  CUTE_STATIC_ASSERT_V(size<1>(CSmemLayout{}) == size<1>(cta_tiler));  // BLK_N
  CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler));  // BLK_K
  CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler));  // BLK_K


  CUTE_STATIC_ASSERT_V(congruent(select<0,2>(shape_MNK), dA));         // dA strides for shape MK
  CUTE_STATIC_ASSERT_V(congruent(select<1,2>(shape_MNK), dB));         // dB strides for shape NK
  CUTE_STATIC_ASSERT_V(congruent(select<0,1>(shape_MNK), dC));         // dC strides for shape MN

    //
    // Full and Tiled Tensors
    //

    // Represent the full tensors
    Tensor mA = make_tensor(make_gmem_ptr(A), select<0,2>(shape_MNK), dA); // (M,K)
    Tensor mB = make_tensor(make_gmem_ptr(B), select<1,2>(shape_MNK), dB); // (N,K)
    Tensor mC = make_tensor(make_gmem_ptr(C), select<0,1>(shape_MNK), dC); // (M,N)

    // Get the appropriate blocks for this thread block (still from global memory)
    auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _); // (m,n,k) coord for coordinate (again, cta = cooperative thread arrays)
    Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{}); // (BLK_M, BLK_K,k)
    //                                                  ^-- a projection
    Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{}); // (BLK_N, BLK_K,k)
    Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{}); // (BLK_M, BLK_N)

#if DEBUG
    if (thread0()) {
        print(cta_coord);
        print(": global tensor:\n");
        print(mA); print("\n");
        print(mB); print("\n");
        print(mC); print("\n");

        print(": thread block should look at:\n");
        print(gA); print("\n");
        print(gB); print("\n");
        print(gC); print("\n");
    }
#endif

    // shared memory buffers
    __shared__ TA smemA[cosize_v<ASmemLayout>];
    __shared__ TB smemB[cosize_v<BSmemLayout>];
    Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout); // (BLK_M, BLK_K)
    Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout); // (BLK_N, BLK_K)

    //
    // Partition the copying of A and B tiles across the threads
    //

    // Example of simple raked partitioning of ThreadLayouts tA|tB over data A|B tiles
    //                    ^------- non-contiguous, strided partitioning

    Tensor tAgA = local_partition(gA, tA, threadIdx.x); // (THR_M, THR_K, k)
    Tensor tAsA = local_partition(sA, tA, threadIdx.x); // (THR_M, THR_K)

    Tensor tBgB = local_partition(gB, tB, threadIdx.x); // (THR_N, THR_K, k)
    Tensor tBsB = local_partition(sB, tB, threadIdx.x); // (THR_N, THR_K)

    CUTE_STATIC_ASSERT_V(size<0>(tAgA) == size<0>(tAsA));                // THR_M
    CUTE_STATIC_ASSERT_V(size<1>(tAgA) == size<1>(tAsA));                // THR_K
    CUTE_STATIC_ASSERT_V(size<0>(tBgB) == size<0>(tBsB));                // THR_N
    CUTE_STATIC_ASSERT_V(size<1>(tBgB) == size<1>(tBsB));                // THR_K


    //
    // Define A/B partitioning and C accumulators
    //

    // Example of partitioning via projections of a ThreadLayout tC

    // we basically select which part of the block participates in the thread level computation
    
    //  read tCsA as tile of shape C from memory of sA for the given threadIdx.x (index to slice for)

    // Partition sA (BLK_M, BLK_K) by the rows of tC
    Tensor tCsA = local_partition(sA, tC, threadIdx.x, Step<_1, X>{}); // (THR_M, BLK_K)
    // Partition sB (BLK_N, BLK_K) by the cols of tC
    Tensor tCsB = local_partition(sB, tC, threadIdx.x, Step<X, _1>{}); // (THR_N, BLK_K)
    // Partition gC (M,N) by the tile of tC
    Tensor tCgC = local_partition(gC, tC, threadIdx.x, Step<_1, _1>{}); // (THR_M, THR_N)

    // Allocate accumulators -- smae shape/layout as the partitioned data
    Tensor tCrC = make_tensor_like(tCgC);
    
      CUTE_STATIC_ASSERT_V(size<0>(tCrC) == size<0>(tCgC));                // THR_M
      CUTE_STATIC_ASSERT_V(size<0>(tCrC) == size<0>(tCsA));                // THR_M
      CUTE_STATIC_ASSERT_V(size<1>(tCrC) == size<1>(tCgC));                // THR_N
      CUTE_STATIC_ASSERT_V(size<1>(tCrC) == size<0>(tCsB));                // THR_N
      CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCsB));                // BLK_K


    // clear the accumulator
    clear(tCrC);

#if DEBUG
  if(thread0()) {
    print("  mA : "); print(  mA); print("\n");
    print("  gA : "); print(  gA); print("\n");
    print("  sA : "); print(  sA); print("\n");
    print("tAgA : "); print(tAgA); print("\n");
    print("tAsA : "); print(tAsA); print("\n");
  }
  if(thread0()) {
    print("  mB : "); print(  mB); print("\n");
    print("  gB : "); print(  gB); print("\n");
    print("  sB : "); print(  sB); print("\n");
    print("tBgB : "); print(tBgB); print("\n");
    print("tBsB : "); print(tBsB); print("\n");
  }

  if(thread0()) {
    print("  mC : "); print(  mC); print("\n");
    print("  gC : "); print(  gC); print("\n");
    print("tCsA : "); print(tCsA); print("\n");
    print("tCsB : "); print(tCsB); print("\n");
    print("tCgC : "); print(tCgC); print("\n");
    print("tCrC : "); print(tCrC); print("\n");
  }
#endif

  //
  // Example of actual mainloop
  //
  auto K_TILE_MAX = size<2>(tAgA);

  for (int k_tile = 0; k_tile < K_TILE_MAX; ++k_tile) {
    // copy gmem to smem

    copy(tAgA(_,_,k_tile), tAsA); // tile of shape A from gmem A to tile of shape A into smem A
    copy(tBgB(_,_,k_tile), tBsB);


        // these copies could use the async copy engine so let us wait for all to arrive

    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

        // shared memory to register C gemm
    gemm(tCsA, tCsB, tCrC); // (THR_M, THR_N) += (THR_M, THR_K) * (THR_N, THR_K) (einstein index notation I guess)
        // this would have to expand to a triple for loop to make use of a custom 
        // tiled_mma call

    __syncthreads();

  }

  axpby(alpha, tCrC, beta, tCgC);

}

// Setup params for a TN GEMM
// Use padded m-major smem sA, padded n-major smem sB, and k-major threads tA|tB
template <class TA, class TB, class TC,
          class Alpha, class Beta>
void
gemm_tn(int m, int n, int k,
        Alpha alpha,
        TA const* A, int ldA,
        TB const* B, int ldB,
        Beta beta,
        TC      * C, int ldC,
        cudaStream_t stream = 0)
{
    using namespace cute;
    // from the outside of the kernel we define the layouts of the
    // shared memory tiles, the thread/register tiles etc.

    auto M = int(m);
    auto N = int(n);
    auto K = int(k);
    auto problem_shape = make_shape(M, N, K);                     // (M, N, K)

    // define TN strides (mixed) (d for device)
    auto dA = make_stride(ldA, Int<1>{});                      // (dM, dK)
    auto dB = make_stride(ldB, Int<1>{});                      // (dN, dK)
    auto dC = make_stride(Int<1>{}, ldC);                      // (dM, dN)

#if DEBUG
    print(problem_shape);
    print("\n");
    print(dA);
    print("\n");
    print(dB);
    print("\n");
    print(dC);
    print("\n");
#endif

    // Define CTA (cooperative-thread array, i.e. thread block) tile size (static)
    auto bM = Int<128>{}; // (b for block)
    auto bN = Int<128>{};
    auto bK = Int<  8>{};
    auto cta_tiler = make_shape(bM, bN, bK);                   // (BLK_M, BLK_N, BLK_K)

    // Define the smem layouts (static) (s for shared)
    // auto sA = make_layout(make_shape(bM, bK), LayoutRight{});   // (m,k) -> smem_idx; k-major
    // auto sB = make_layout(make_shape(bN, bK), LayoutRight{});   // (n,k) -> smem_idx; k-major

    auto sA = make_layout(make_shape(bM, bK), make_stride(Int<1>{}, bM+Int<1>{}));   // (m,k) -> smem_idx; k-major
    auto sB = make_layout(make_shape(bN, bK), make_stride(Int<1>{}, bN+Int<1>{}));   // (n,k) -> smem_idx; k-major
    auto sC = make_layout(make_shape(bM, bN)); // LayoutLeft by default // (m,n) -> smem_idx; m-major

#if DEBUG
    print("shared layouts");
    print("\n");
    print(sA);
    print("\n");
    print(sB);
    print("\n");
    print(sC);
    print("\n");
#endif

    // Define the thread layouts (static) (t for thread)
    // this depends on the specific intrinsic that we want to use
    auto tA = make_layout(make_shape(Int<32>{}, Int< 8>{}), LayoutRight{});  // (m,k) -> thr_idx; k-major
    auto tB = make_layout(make_shape(Int<32>{}, Int< 8>{}), LayoutRight{});  // (n,k) -> thr_idx; k-major
    auto tC = make_layout(make_shape(Int<16>{}, Int<16>{}), LayoutRight{});  // (m,n) -> thr_idx; m-major

#if DEBUG
    print("thread layouts");
    print("\n");
    print(tA);
    print("\n");
    print(tB);
    print("\n");
    print(tC);
    print("\n");
#endif

    // we like to output square tiles if possible as this has the best balance
    // of memory ops and floating point ops?


    dim3 dimGrid(size(ceil_div(M, bM)),
                 size(ceil_div(N, bN)));
    dim3 dimBlock(size(tC));

#if DEBUG
    print("dimGrid\n");
    print(dimGrid);
    print("dimBlock\n");
    print(dimBlock);
    print("\n");
#endif


    gemm_device<<<dimGrid, dimBlock, 0, stream>>>
        (problem_shape, cta_tiler,
         A, dA, sA, tA,
         B, dB, sB, tB,
         C, dC, sC, tC,
         alpha, beta);
}

template <class TA, class TB, class TC,
          class Alpha, class Beta>
void
gemm(char transA, char transB, int m, int n, int k,
     Alpha alpha,
     TA const* A, int ldA,
     TB const* B, int ldB,
     Beta beta,
     TC      * C, int ldC,
     cudaStream_t stream = 0)
{
  if (transA == 'N' && transB == 'T') {
    // return gemm_nt(m, n, k, alpha, A, ldA, B, ldB, beta, C, ldC, stream);
    assert(false && "Not implemented");
  } else
  if (transA == 'T' && transB == 'N') {
    // assert(false && "Not implemented");
    return gemm_tn(m, n, k, alpha, A, ldA, B, ldB, beta, C, ldC, stream);
  }
  assert(false && "Not implemented");
}

int main(int argc, char **argv) {

  int m = 5120;
  if (argc >= 2)
    sscanf(argv[1], "%d", &m);

  int n = 5120;
  if (argc >= 3)
    sscanf(argv[2], "%d", &n);

  int k = 4096;
  if (argc >= 4)
    sscanf(argv[3], "%d", &k);

  char transA = 'T';
  if (argc >= 5)
    sscanf(argv[4], "%c", &transA);

  char transB = 'N';
  if (argc >= 6)
    sscanf(argv[5], "%c", &transB);

  using TA = float;
  using TB = float;
  using TC = float;
  using TI = float;

  TI alpha = 1.0;
  TI beta = 0.0;

  std::cout << "M = " << m << std::endl;
  std::cout << "N = " << n << std::endl;
  std::cout << "K = " << k << std::endl;
  std::cout << "C = A^" << transA << " B^" << transB << std::endl;

  cute::device_init(0);

  thrust::host_vector<TA> h_A(m * k);
  thrust::host_vector<TB> h_B(n * k);
  thrust::host_vector<TC> h_C(m * n);

  for (int j = 0; j < m * k; ++j)
    h_A[j] = static_cast<TA>(2 * (rand() / double(RAND_MAX)) - 1);
  for (int j = 0; j < n * k; ++j)
    h_B[j] = static_cast<TB>(2 * (rand() / double(RAND_MAX)) - 1);
  for (int j = 0; j < m * n; ++j)
    h_C[j] = static_cast<TC>(-1);

  thrust::device_vector<TA> d_A = h_A;
  thrust::device_vector<TB> d_B = h_B;
  thrust::device_vector<TC> d_C = h_C;

  double gflops = (2.0 * m * n * k) * 1e-9;

  GPU_Clock timer;

  int ldA = 0, ldB = 0, ldC = m;

  if (transA == 'N') {
    ldA = m;
  } else if (transA == 'T') {
    ldA = k;
  } else {
    assert(false);
  }

  if (transB == 'N') {
    ldB = k;
  } else if (transB == 'T') {
    ldB = n;
  } else {
    assert(false);
  }
  // Run once
  d_C = h_C;
  gemm(transA, transB, m, n, k, alpha, d_A.data().get(), ldA, d_B.data().get(),
       ldB, beta, d_C.data().get(), ldC);
  CUTE_CHECK_LAST();
  thrust::host_vector<TC> cute_result = d_C;

  // Timing iterations
#if !DEBUG
  const int timing_iterations = 100;
  timer.start();
  for (int i = 0; i < timing_iterations; ++i) {
    gemm(transA, transB, m, n, k, alpha, d_A.data().get(), ldA,
         d_B.data().get(), ldB, beta, d_C.data().get(), ldC);
  }
  double cute_time = timer.seconds() / timing_iterations;
  CUTE_CHECK_LAST();
  printf("CUTE_GEMM:     [%6.1f]GFlop/s  (%6.4f)ms\n", gflops / cute_time,
         cute_time * 1000);
#endif
  return 0;
}
