# Third-party notices

The vllm-pqx plugin is pure Python. It includes no C++ or CUDA code.
The following notices identify the sources of the external kernels.

## exllamav3 v1.7.4

[Upstream](https://github.com/turboderp-org/exllamav3) commit
`813d9d3f13379770e260b9178a465fcb75ddf6fc` uses the MIT license.
The SHA-256 of its LICENSE file is
`27a32b6263fcd96c79d3beeecf221c4366780bdf15ad51986f48650bd7369bff`.

`pqx_ext` includes upstream kernels and derived bindings.
The mixed-rate kernels in `pqx_ext` and `optionb_moe_ext` adapt the upstream
`exl3_moe_coop_dp4a.cu`, `exl3_moe_coop.cu`, and `exl3_moe_coop_kernel.cuh`.
The plan header and its Python bindings are original code.
The following MIT notice applies to the upstream code and its derivatives.

```
MIT License

Copyright (c) 2025 Turboderp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## rocm_wmma_gemm (vendored by exllamav3 for its ROCm WMMA GEMM), MIT

Files (in the separate `pqx_ext` source repository): `csrc/vendor/exllamav3_ext/rocm/vendor/rocm_wmma_gemm/`. License file in the same directory.
ROCm builds only.

```
MIT License

Copyright (c) 2024 Adel Johar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
