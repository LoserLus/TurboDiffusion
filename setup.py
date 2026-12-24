""" 
Copyright (c) 2025 by TurboDiffusion team.

Licensed under the Apache License, Version 2.0 (the "License");

Citation (please cite if you use this code):

@article{zhang2025turbodiffusion,
  title={TurboDiffusion: Accelerating Video Diffusion Models by 100-200 Times},
  author={Zhang, Jintao and Zheng, Kaiwen and Jiang, Kai and Wang, Haoxu and Stoica, Ion and Gonzalez, Joseph E and Chen, Jianfei and Zhu, Jun},
  journal={arXiv preprint arXiv:2512.16093},
  year={2025}
}
"""

from pathlib import Path
import torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ops_dir = Path(__file__).parent / "turbodiffusion" / "ops"
cutlass_dir = ops_dir / "cutlass"

nvcc_flags = [
    "-O3",
    "-std=c++17",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
    "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
    "--use_fast_math",
    "--ptxas-options=--verbose,--warn-on-local-memory-usage",
    "-lineinfo",
    "-DCUTLASS_DEBUG_TRACE_LEVEL=0",
    "-DNDEBUG",
    "-Xcompiler",
    "-fPIC"
]

if torch.version.hip is not None:
    # These options are specific to nvcc/ptxas and are rejected by hipcc.
    nvcc_flags = [flag for flag in nvcc_flags if not flag.startswith("--ptxas-options=")]
    if "--threads" in nvcc_flags:
        _threads_index = nvcc_flags.index("--threads")
        del nvcc_flags[_threads_index:_threads_index + 2]

# HIP uses PyTorch/ROCm architecture selection; NVIDIA -gencode targets
# are only valid for the CUDA build.
if torch.version.hip is not None:
    cc_flag = []
else:
    cc_flag = [
        "-gencode", "arch=compute_120a,code=sm_120a",
        "-gencode", "arch=compute_100,code=sm_100",
        "-gencode", "arch=compute_90,code=sm_90",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_80,code=sm_80"
    ]
ext_modules = [
    CUDAExtension(
        name="turbo_diffusion_ops",
        sources=[
            "turbodiffusion/ops/bindings.cpp",
            "turbodiffusion/ops/quant/quant.cu", 
            "turbodiffusion/ops/norm/rmsnorm.cu",
            "turbodiffusion/ops/norm/layernorm.cu",
            "turbodiffusion/ops/gemm/gemm.cu"
        ],
        extra_compile_args={
            "cxx": ["-O3", "-std=c++17"],
            "nvcc": nvcc_flags + ["-DEXECMODE=0"] + cc_flag + (["--threads", "4"] if torch.version.hip is None else []),
        },
        include_dirs=[
            cutlass_dir / "include",
            cutlass_dir / "tools" / "util" / "include",
            ops_dir 
        ],
        libraries=["cuda"],
    )
]

# HIP uses the Triton BW1000 implementation selected in ops/core.py; do not
# require the CUDA/CUTLASS extension or an initialized CUTLASS submodule.
if torch.version.hip is not None:
    ext_modules = []

setup(
    packages=find_packages(
        exclude=("build", "csrc", "include", "tests", "dist", "docs", "benchmarks")
    ),
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
