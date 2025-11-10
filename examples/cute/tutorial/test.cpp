#include <cassert>
#include <cstdio>
#include <cstdlib>

#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

#include <cute/tensor.hpp>

// #include "cutlass/util/GPU_Clock.hpp"
// #include "cutlass/util/helper_cuda.hpp"
// #include "cutlass/util/print_error.hpp"

int main(int argc, char **argv) {
  using namespace cute;

#if 0
  auto i = Int<128>{};

  Layout s8 = make_layout(Int<8>{});
  Layout s2xs4 = make_layout(make_shape(Int<2>{}, Int<4>{}));
  Layout weird =
      make_layout(Shape<Shape<_2, _2>, _2>{}, Stride<Stride<_4, _1>, _2>{});

  print(s8);
  print("\n");
  print(s2xs4);
  print("\n");
  print_layout(s2xs4);

  print(weird);
  print("\n");
  print_layout(weird);
  print(weird(1));
  print("\n");
  print(weird(4));
  print("\n");
  print(weird(0, 2));
  print("\n");
  print(weird(0, 7));
  print("\n");
  print(idx2crd(_4{}, weird));
  print("\n");
  printf("Hello, cutlass! %d\n", i());

  auto a = Layout<Shape<_2, Shape<_1, _6>>, Stride<_1, Stride<_6, _2>>>{};
  auto result = coalesce(a); // _12:_1

  print(a);
  print("\n");
  print_layout(a);
  print(result);
  print("\n");

  auto a_simple = coalesce(a, Step<_1, _1>{});
  print(a_simple);
  print("\n");

  auto b = Layout<Shape<_6>, Stride<_4>>{};
  print(b);
  print("\n");
  Layout bc = complement(b, _24{});
  print(bc);
  print("\n");
  print_layout(Layout<Shape<Shape<_2, _2>, Shape<_3, _2>>,
                      Stride<Stride<_1, _6>, Stride<_2, _12>>>{});

  {
    using TA = double;
    TiledCopy copyA =
        make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TA>{},
                        Layout<Shape<_32, _8>>{}, // Thr layout 32x8 m-major
                        Layout<Shape<_4, _1>>{}); // Val layout  4x1 m-major

    print("Copy A:\n");
    print(copyA);
    print("\n");
    print_latex(copyA);
  }
#endif

  // NT kernel

  using f_t = double;
  using TA = f_t;
  using TB = f_t;
  using TC = f_t;
  // int shrink_by = 64;
  int m = 5120;
  int n = 5120;
  int k = 4096;
  auto M = int(m);
  auto N = int(m);
  auto K = int(m);
  auto shape_MNK = make_shape(M, N, K); // (M, N, K)
  auto dA = make_stride(Int<1>{}, M);   // (dM, dK)
  auto dB = make_stride(Int<1>{}, N);   // (dN, dK)
  auto dC = make_stride(Int<1>{}, M);   // (dM, dN)
                                        // Define CTA tile sizes (static)
  auto bM = Int<64>{};
  auto bN = Int<32>{};
  auto bK = Int<16>{};
  auto cta_tiler = make_shape(bM, bN, bK); // (BLK_M, BLK_N, BLK_K)

  // Define the smem layouts (static)
  auto sA_layout =
      make_layout(make_shape(bM, bK)); // (m,k) -> smem_idx; m-major
  auto sB_layout =
      make_layout(make_shape(bN, bK)); // (n,k) -> smem_idx; n-major
  auto sC_layout =
      make_layout(make_shape(bM, bN)); // (m,n) -> smem_idx; m-major



  // Define the thread layouts (static)
  // hopper tensor core 128 threads
  TiledMMA mma = make_tiled_mma(
      SM90_16x8x4_F64F64F64F64_TN{},
      Layout<Shape<_2, _2>>{}, // 2x2 warps (to fill up threadblock)
      Tile<Layout<_8, _2>>{}); // M-perm

  // TiledCopy copyA =
  //     make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TA>{},
  //                     Layout<Shape<_32, _8>>{}, // Thr layout 32x8 m-major
  //                     Layout<Shape<_4, _1>>{}); // Val layout  4x1 m-major
  //
  TiledCopy copyA =
      make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TA>{},
                      Layout<Shape<_32, _4>>{}, // Thr layout 32x8 m-major
                      Layout<Shape<_2, _1>>{});  // Val layout  4x1 m-major

  // TiledCopy copyB =
  //     make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TB>{},
  //                     Layout<Shape<_32, _8>>{}, // Thr layout 32x8 n-major
  //                     Layout<Shape<_4, _1>>{}); // Val layout  4x1 n-major
  TiledCopy copyB =
      make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TB>{},
                      Layout<Shape<_32, _4>>{}, // Thr layout 32x8 n-major
                      Layout<Shape<_2, _1>>{});  // Val layout  4x1 n-major
  print("copyA:\n");
  print(copyA);
  print("\n");

  print("copyB:\n");
  print(copyB);
  print("\n");

  print("mma:\n");
  print(mma);
  print("\n");

  using ASmemLayout = decltype(sA_layout);
  using BSmemLayout = decltype(sB_layout);
  using CSmemLayout = decltype(sC_layout);

  print("size of copyA:\n");
  print(size(copyA));
  print("\n");
  print("size of copyB:\n");
  print(size(copyB));
  print("\n");
  print("size of mma:\n");
  print(size(mma));
  print("\n");

  // Preconditions
#if 1
  CUTE_STATIC_ASSERT_V(rank(shape_MNK) == Int<3>{}); // (M, N, K)
  CUTE_STATIC_ASSERT_V(rank(cta_tiler) == Int<3>{}); // (BLK_M, BLK_N, BLK_K)

  CUTE_STATIC_ASSERT_V(size(copyA) == size(mma)); // NumThreads
  CUTE_STATIC_ASSERT_V(size(copyB) == size(mma)); // NumThreads

  static_assert(is_static<ASmemLayout>::value);
  static_assert(is_static<BSmemLayout>::value);
  static_assert(is_static<CSmemLayout>::value);

  CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler)); // BLK_M
  CUTE_STATIC_ASSERT_V(size<0>(CSmemLayout{}) == size<0>(cta_tiler)); // BLK_M
  CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<1>(cta_tiler)); // BLK_N
  CUTE_STATIC_ASSERT_V(size<1>(CSmemLayout{}) == size<1>(cta_tiler)); // BLK_N
  CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler)); // BLK_K
  CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler)); // BLK_K

  CUTE_STATIC_ASSERT_V(
      congruent(select<0, 2>(shape_MNK), dA)); // dA strides for shape MK
  CUTE_STATIC_ASSERT_V(
      congruent(select<1, 2>(shape_MNK), dB)); // dB strides for shape NK
  CUTE_STATIC_ASSERT_V(
      congruent(select<0, 1>(shape_MNK), dC)); // dC strides for shape MN
#endif

#if 1

  f_t *A = new f_t[M * K];
  f_t *B = new f_t[N * K];
  f_t *C = new f_t[M * N];

  Tensor mA =
      make_tensor(make_gmem_ptr(A), select<0, 2>(shape_MNK), dA); // (M,K)
  Tensor mB =
      make_tensor(make_gmem_ptr(B), select<1, 2>(shape_MNK), dB); // (N,K)
  Tensor mC =
      make_tensor(make_gmem_ptr(C), select<0, 1>(shape_MNK), dC); // (M,N)

  print("mA:\n");
  print(mA);
  print("\n");

  // get blocks for thread block 0
  //
  int tidx = 0;
  int tidy = 0;

  auto cta_coord = make_coord(tidx, tidy, _); // (m, n, k)
  Tensor gA = local_tile(mA, cta_tiler, cta_coord,
                         Step<_1, X, _1>{}); // (BLK_M, BLK_K, k)
  Tensor gB = local_tile(mB, cta_tiler, cta_coord,
                         Step<X, _1, _1>{}); // (BLK_N, BLK_K, k)
  Tensor gC =
      local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{}); // (BLK_M, BLK_N)

  print("--------------------------\n");
  print("gA:\n");
  print(gA);
  print("\n");

  print("gB:\n");
  print(gB);
  print("\n");

  print("gC:\n");
  print(gC);
  print("\n");

  double *smemA = new double[cosize_v<decltype(sA_layout)>];
  double *smemB = new double[cosize_v<decltype(sB_layout)>];
  Tensor sA = make_tensor(make_smem_ptr(smemA), sA_layout); // (BLK_M,BLK_K)
  Tensor sB = make_tensor(make_smem_ptr(smemB), sB_layout); // (BLK_N,BLK_K)

  print("sA:\n");
  print(sA);
  print("\n");

  print("sB:\n");
  print(sB);
  print("\n");

  // we now make use of the tiled copy a to slice the global and shared memory
  // into the register tensor that we want to look at

  print("--------------------------\n");

  ThrCopy thr_copy_a = copyA.get_slice(tidx);
  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tAsA = thr_copy_a.partition_D(sA);
  Tensor tArA = make_fragment_like(tAsA);

  print("tAgA:\n");
  print(tAgA);
  print("\n");

  print("tAsA:\n");
  print(tAsA);
  print("\n");

  print("tArA:\n");
  print(tArA);
  print("\n");

  ThrCopy thr_copy_b = copyB.get_slice(tidy);
  Tensor tBgB = thr_copy_b.partition_S(gB);
  Tensor tBsB = thr_copy_b.partition_D(sB);
  Tensor tBrB = make_fragment_like(tBsB);

  print("tBgB:\n");
  print(tBgB);
  print("\n");

  print("tBsB:\n");
  print(tBsB);
  print("\n");

  print("tBrB:\n");
  print(tBrB);
  print("\n");

  ThrMMA thr_mma = mma.get_slice(tidx);
  Tensor tCsA = thr_mma.partition_A(sA);
  Tensor tCsB = thr_mma.partition_B(sB);
  Tensor tCgC = thr_mma.partition_C(gC);

  print("---------- ThrMMA (shared) ----------------\n");

  print("tCsA:\n");
  print(tCsA);
  print("\n");

  print("tCsB:\n");
  print(tCsB);
  print("\n");

  print("tCgC:\n");
  print(tCgC);
  print("\n");

  // Allocate registers for pipelining
  Tensor tCrA = thr_mma.make_fragment_A(tCsA); // (MMA,MMA_M,MMA_K)
  Tensor tCrB = thr_mma.make_fragment_B(tCsB); // (MMA,MMA_N,MMA_K)
  // Allocate the accumulators -- same size as the projected data
  Tensor tCrC = thr_mma.make_fragment_C(tCgC); // (MMA,MMA_M,MMA_N)

  print("----------ThrMMA fragment (registers) --------------\n");

  print("tCrA:\n");
  print(tCrA);
  print("\n");

  print("tCrB:\n");
  print(tCrB);
  print("\n");

  print("tCrC:\n");
  print(tCrC);
  print("\n");

  print("--------------------------\n");
  print("tCrA(_, _, 0):\n");
  print(tCrA(_, _, 0));
  print("\n");

  delete[] A;
  delete[] B;
  delete[] C;

#endif
  return 0;
}
