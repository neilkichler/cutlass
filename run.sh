#!/bin/sh
LD_PRELOAD=/usr/lib64/libcuda.so.1 ./build/test/unit/gemm/device/cutlass_test_unit_gemm_device_tensorop_f64
