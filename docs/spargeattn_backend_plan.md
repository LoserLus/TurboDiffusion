# SpargeAttn (gfx936) 稀疏注意力后端适配规划

- 日期：2026-12-26
- 基线分支：`feature/bw1000-gfx936-humming-das`（内部使用，保持不动，作为精度/性能对照）
- 适配分支：`feature/bw1000-gfx936-spargeattn`（从基线 HEAD `3f2e891` 创建）
- 适配对象：`/public/home/aclgq69tzp/tubrodiffusion-work/spargeattn`（`develop` @ `4520870`）
- 目标：在保留全部既有后端和 humming-das 优化的前提下，新增一个基于该仓库原生 DTK gfx936 内核的稀疏注意力后端，并完成单测、精度和端到端性能验证。

## 1. 背景与目标

当前 `TurboDiffusion` 的 H3 I2VA 稀疏注意力存在多条路径：

- `turbodiffusion/h3/attention.py` 中通过 `backend` 分派：`sdpa`、`sparge_attn`、`sparge_attn_int8_fp16`、`sparge_attn_int8_pv`、`bw_sparse_hip`。
- resident 路径 `turbodiffusion/inference/h3_i2va_resident.py` 在 gfx936 上默认把 `dit.attn_backend` 设为 `sparge_attn_int8_fp16`；`RESIDENT_REQUEST_FAST=0` 且设置 `RESIDENT_ATTN_BACKEND` 时可覆盖。
- 默认配置 `configs/h3_i2va_w8a8.yaml` 中 `dit.attn_backend: sparge_attn`，`sparge_attn_topk: 0.5`，`sparge_attn_pre_sink_length: auto`，`sparge_attn_post_sink_length: 0`。
- 仓库内已有一份 `spas_sage_attn/`（`bw1000.py`、`kernels.py`、`cdf.py`、`autotune.py`、`core.py`），是面向 BW1000 的 Triton 兼容实现（顶层包名 `spas_sage_attn`），与本次要适配的上游 `spargeattn` 仓库**包名相同**。
- H3 的稀疏选块策略：使用 `turbodiffusion/h3/pooling.py:get_block_map` 做 mean-pooled QK top-k（gfx936 上 Q 块 128、K 块 64），再通过 `attention.py:_add_sink_blocks` 将前缀/后缀 conditioning token 对应的 query 行和 key 列强制补成 dense；生成的 `mask_id` 传给 `spas_sage_attn.block_sparse_sage2_attn_cuda`，或在 native 后端下转成 CSR-like plan 传给自有 HIP 库。序列长度 < 128 时直接退回 SDPA。

已知基线遗留问题（本分支不改动、不混入）：10 s 请求的 ghosting/质量问题和若干精度问题；保留 `feature/bw1000-gfx936-humming-das` 分支便于后续二分定位。

## 2. 新后端仓库能力盘点（`spargeattn`）

### 2.1 构建与安装

- 标准包名 `spas_sage_attn`，`setup.py` 在 `torch.version.hip is not None` 时走 `get_dtk_extensions()`，支持 `gfx936`/`gfx938`/`gfx92a`。
- 默认编译三个 DTK 架构；可用 `SPARGE_GFX_ARCHS=gfx936`（或 `PYTORCH_ROCM_ARCH`）限制目标架构。
- 优先探测并使用 DTK `aicc`（`SPARGE_GFX936_COMPILER` 可覆盖）；使用 `aicc` 时附加 `-fno-gpu-rdc -mcode-object-version=5`，与节点上容器要求一致。
- 产物是 `spas_sage_attn._qattn`（源文件包含 `qk_int8_sv_int8_cuda_gfx936.cu`、`qk_int8_sv_b16_cuda_gfx936.cu`、`qk_int8_sv_fp8_cuda_gfx938.cu`、`qk_int4_sv_uint8_cuda_gfx936.cu`、`varlen_gfx936.cpp`、`pybind.cpp`），以及 NVIDIA 路径的 `_fused`。
- 仓库自带 `tests/test_gfx936_attention.py` 和 `tools/verify_gfx936_int8.py` / `tools/verify_gfx936_int4.py`，可先在容器内单独构建验证。

### 2.2 gfx936 可用的 Python API

主推 API：`from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda`

- 支持 `precision="int8"`（默认，head_dim 64/128）、`"int8_bf16"`（head_dim 128）、`"int4"`（head_dim 128，要求 Q/KV 等长且 head 比例 1 或 4 的倍数）；`"int8_fp8"` 仅 gfx938/gfx92a，gfx936 不可用。
- 支持 `tensor_layout="NHD"`（默认）/`"HND"`，输出默认 `torch.bfloat16`（也可 FP16）。
- 支持 `topk` 或 `cdfthreshd`（二选一）、`simthreshd1`、`pvthreshd`、`attention_sink`、`smooth_k`、`return_sparsity`。
- 支持 packed varlen：传入 `cu_seqlens_q` / `cu_seqlens_k`（int32 前缀和），Q/K/V 形状 `(total_tokens, heads, head_dim)`；每条 KV 序列最长 65536 tokens；空 KV 序列输出 0；`is_causal=True` 时 Q 与 KV 末尾对齐。
- `spas_sage2_attn_meansim_cuda` / `spas_sage_attn_meansim_*` 等其余入口在 HIP 上要求 NVIDIA CUDA；gfx936 上只走 `meansim_topk`（含 varlen）路径。
- **`block_sparse_sage2_attn_cuda` 在 `torch.version.hip is not None` 时直接抛 `NotImplementedError`**，因此当前 H3 通过 `mask_id` 传入自定义块掩码的调用方式**不能直接套用**到新仓库。

## 3. 关键差距与设计决策

### 3.1 顶层包名冲突

两个仓库都提供顶层 `spas_sage_attn`：

- 当前容器（`lyl_turbodiffusion_verify_1224`，DTK 7.2 / torch 2.13 hip）中 `import spas_sage_attn` 命中 `/workspace/TurboDiffusion/spas_sage_attn`（vendored 版），且该目录没有编译 `_qattn`，直接导入 `_qattn` 会 `ModuleNotFoundError`。
- 推荐方案（待实施阶段确认）：
  1. 在容器镜像/专用 venv 中以 `pip install --no-build-isolation --no-deps /workspace/spargeattn`（或先在源码目录 `setup.py build_ext --inplace` 再安装）安装上游版 `spas_sage_attn`，包含 `_qattn` 扩展。
  2. 适配分支中把 vendored 兼容实现移到不冲突的位置（例如保留为 `turbodiffusion/h3/sparse/legacy_spas/` 或改包名），只在旧后端显式引用；新后端从已安装的上游 `spas_sage_attn` 导入。
  3. 增加导入诊断日志（打印 `spas_sage_attn.__file__` 和 `_qattn.__file__`），避免路径遮蔽再次发生。
- 备选方案：新后端通过独立包名/独立 venv 加载上游仓库（需要处理扩展模块名 `spas_sage_attn._qattn` 的加载）；优先选方案 1，改动小且清晰。

### 3.2 选块与 sink 语义差异

- H3 当前策略依赖精确的 `mask_id`：pooled QK top-k + 前缀/后缀 sink 按块对齐、对尾部不完整块按真实长度处理。
- 新仓库 `meansim_topk_cuda` 内部选块算法（simthreshd + topk + CDF）与 H3 的 `get_block_map` 不是同一套；`attention_sink` 仅在内核中保护首个 block（`block == 0`）的语义，是否等价于 H3 的 prefix+suffix sink 需要实测确认。
- 推荐分两步：
  1. **快速路径 A（先做）**：用 `spas_sage2_attn_meansim_topk_cuda(..., precision="int8"/"int8_bf16", topk=0.5, smooth_k=True, attention_sink=True/False)` 做直连适配，确认 gfx936 内核可用、性能与数值基线；记录与 `sdpa`/旧后端的差异，明确 sink 语义差异带来的精度影响。
  2. **精确路径 B（若 A 的 sink 不满足要求）**：在 `spargeattn` 的 DTK 扩展中补一个 gfx936 的 block-sparse/LUT 入口（复用已有的 `qk_int8_sv_*_gfx936` 内核，仓库测试已直接以 LUT 调用这些内核；或把 H3 的 mask 作为显式 LUT 传入），保持 H3 原有选块+sink 策略不变，仅更换底层内核。
- 若采用路径 B，需要同时适配 128×64 块、partial tail block、Q/K 长度不等（Q 可能 > KV）以及 `scale`；并确认 `precision` 支持范围（int8 / int8_bf16）。

### 3.3 接入点清单

新增后端名（暂定 `spargeattn_gfx936`，实现时再定），需要同步修改：

- `turbodiffusion/h3/attention.py`：backend 分派、输入校验、HND/NHD 转置、scale、短序列 (<128) SDPA 回退、导入错误提示。
- `turbodiffusion/h3/dit/processor.py`：`attn_backend` 白名单（日志、pre-sink 自动计算 `_apply_sparge_sinks`、precompute 路径）以及 `sparge_attn_*` 参数传递。
- `turbodiffusion/h3/dit/model.py`：`configure_sparge` / `attention_fn` 调用参数已通用，检查无需额外改动。
- `turbodiffusion/h3/request/op_hnd.py`、`x3_proj_post.py`、`qb_bind.py`：稀疏注意力调用点；注意其中针对 `sparge_attn_int8_fp16` 的融合/特判分支不能被新后端误触发。
- `turbodiffusion/inference/h3_i2va_resident.py`：resident 默认后端选择（先默认仍为 `sparge_attn_int8_fp16`，通过 `RESIDENT_ATTN_BACKEND=spargeattn_gfx936` 或配置切换做 A/B）。
- `configs/h3_i2va_w8a8.yaml`：新增可选配置说明/示例。
- `tests/test_h3_attention.py`、`tests/test_h3_runtime.py`、`tests/h3_sequence_parallel_check.py`：补充新后端用例。
- `docs/h3_i2va.md`：补充 gfx936 构建与使用文档。

### 3.4 运行环境注意

- 节点上目前有两个运行中的容器：`lyl_td_base1213_1225`（镜像 `sglang:0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b090-20261213-2250`）和 `lyl_turbodiffusion_verify_1224`（镜像 `sglang:1.0.0-ubuntu22.04-dtk2610-py3.12-sf_b090-20261223-2203`），均把 `/public/home/aclgq69tzp/tubrodiffusion-work` 挂载到 `/workspace`。
- 上游 `spargeattn` 源码位于宿主机 `/public/home/aclgq69tzp/tubrodiffusion-work/spargeattn`，容器内对应 `/workspace/spargeattn`。
- 编译必须在对应容器内进行，`.so` 产物不提交仓库（遵循既有 `.gitignore` 规则），新容器需重建；`-mcode-object-version=5` 必须保留。

## 4. 实施步骤

### Phase 0：基线与分支保护
- 记录基线 `feature/bw1000-gfx936-humming-das` 的 commit、现有测试结果与近期 5/10/15 s E2E 日志（`test-output/humming-port-*`）。
- 确认工作分支 `feature/bw1000-gfx936-spargeattn` 不改动基线提交；所有改动只在新分支。

### Phase 1：构建并单独验证上游 `spargeattn`
- 在容器内编译：
  ```bash
  docker exec lyl_turbodiffusion_verify_1224 bash -lc '
    cd /workspace/spargeattn
    SPARGE_GFX_ARCHS=gfx936 python setup.py build_ext --inplace
    python -m pytest tests/test_gfx936_attention.py -v
    python -m tools.verify_gfx936_int8
  '
  ```
- 确认 `_qattn` 在 gfx936 上加载成功、INT8/INT8_BF16/INT4 基础精度与吞吐测试通过；记录与 `sdpa` 的相对误差、吞吐。

### Phase 2：适配层实现
- 新建 `turbodiffusion/h3/sparse/spargeattn_dtk.py`：
  - 校验 gfx936 / HIP / BF16 / head_dim=128 / batch=1；
  - 处理 HND/NHD、`scale=1/sqrt(128)`、contiguous；
  - 封装上游 `spas_sage2_attn_meansim_topk_cuda`（按路径 A），预留路径 B 的 LUT block-sparse 接口；
  - 处理短序列回退 SDPA、导入错误可读提示。
- 解决包名冲突（移走或隔离 vendored `spas_sage_attn`，确保上游包被导入）。
- 在 `attention.py` 增加后端分派，保留所有旧后端分支不变。

### Phase 3：接线与开关
- 更新 `processor.py` / request 调用点 / `h3_i2va_resident.py` 的后端白名单；resident 默认行为保持 `sparge_attn_int8_fp16`，通过配置或环境变量显式选择新后端。
- 保持配置参数 `sparge_attn_topk` / `pre_sink` / `post_sink` 语义一致；必要时新增 `dit.spargeattn_precision` 等配置（需在文档中说明默认值）。

### Phase 4：单元与运行测试
- 扩展 `tests/test_h3_attention.py`：后端分派、layout/scale、短序列回退、非法参数、导入错误。
- 运行现有测试：
  ```bash
  python -m pytest tests/test_h3_attention.py tests/test_h3_runtime.py -v
  python tests/h3_sequence_parallel_check.py
  ```
- 序列表校验：新旧后端输出在相同随机输入下的 relative L2 / cosine / max abs 误差对比。

### Phase 5：精度验证
- 算子级：固定 Q/K/V（BF16、长度 128/193/1024/3136+、带 sink），对比 `sdpa`、`sparge_attn`、`sparge_attn_int8_fp16`、新 `spargeattn_gfx936`（int8 与 int8_bf16 两种 precision）。
- 模型级：同一 seed、同一请求，比较 5 s/10 s 输出与旧后端，重点确认 10 s 已知 ghosting 问题是否由后端引入/放大。
- 记录每轮实验的 commit、配置、环境变量、日志路径。

### Phase 6：性能验证
- 5/10/15 s resident 请求 medians（DiT、decode、encode tail、E2E wall），与基线文档 `docs/humming_port.md` 中数值对比：
  - 5 s: DiT 3.685 s / wall 5.765 s
  - 10 s: DiT 9.626 s / wall 12.492 s
  - 15 s: DiT 18.167 s / wall 21.973 s
- 同时记录 `sparge_attn_int8_fp16` vs 新后端的差值，确认是否值得作为默认后端。

### Phase 7：文档与收尾
- 更新 `docs/h3_i2va.md`（构建/安装/后端选择/精度差异说明）与新增适配记录文档。
- 新分支内提交，保持 `feature/bw1000-gfx936-humming-das` 不变。

## 5. 验证清单

- [ ] `SPARGE_GFX_ARCHS=gfx936` 在 DTK 容器内编译成功，`_qattn` 可导入且架构为 gfx936。
- [ ] 上游 `tests/test_gfx936_attention.py` 通过。
- [ ] `attention_fn` 新后端在短序列、partial block、prefix/suffix sink、非默认 scale、非法输入下的行为符合预期。
- [ ] 现有 `tests/test_h3_attention.py`、`test_h3_runtime.py`、`h3_sequence_parallel_check.py` 全过。
- [ ] 与旧后端/SDPA 的算子级精度对比表完成。
- [ ] 5/10/15 s E2E 精度与性能对比完成。
- [ ] 容器重建后可复现（记录镜像、构建命令、环境变量）。

## 6. 风险与待确认问题

1. **sink 语义是否可等价**：上游 `attention_sink` 只保护首块，无法直接表达 H3 的前缀+后缀 dense 行列；需实测路径 A 精度，若不足则走路径 B 扩展 block-sparse 入口。
2. **包名冲突/安装方式**：vendored `spas_sage_attn` 与上游同名，且当前容器未编译 `_qattn`；需确定镜像安装方式并确保所有 rank 导入一致。
3. **选块策略差异**：上游 topk 算法与 H3 `get_block_map` 不同，稀疏比例的实际含义（保留比例 vs block 数）需在精度/性能实验中校准。
4. **precision 选择**：gfx936 可用 `int8`、`int8_bf16`、`int4`，默认 int8；需确认 H3 head_dim=128 下的最佳精度/性能组合。
5. **短序列与不等长**：Q/K 长度不等、seq < 128 的路径需逐一覆盖；varlen 接口的 `cu_seqlens` 语义与当前 SP8 切片是否匹配需确认。
6. **10 s ghosting 遗留问题**：本分支不修，但需要在对比实验中区分后端误差和既有问题，避免误判。


## 7. 执行结果（2026-12-26）

### 构建与上游测试

- 在 `lyl_turbodiffusion_verify_1224` 容器内执行：
  `SPARGE_GFX_ARCHS=gfx936 python setup.py build_ext --inplace`（`/workspace/spargeattn`），成功生成 `spas_sage_attn/_qattn*.so`。
- 上游测试 `python -m pytest tests/test_gfx936_attention.py`：`15 passed, 53 subtests passed`。

### 实现

- 新增后端名：`spargeattn_gfx936`。
- 新增 `turbodiffusion/h3/sparse/dtk_spargeattn.py`：
  - 直接加载 `/workspace/spargeattn/spas_sage_attn/_qattn*.so`（可用 `SPARGEATTN_QATTN_SO` 覆盖），避免与仓库内 vendored `spas_sage_attn/` 冲突；
  - 复用 H3 现有的 `get_block_map` + `_add_sink_blocks` 选块/sink 策略，将 `mask_id` 转成 DTK 增量 LUT 与计数；
  - Triton 融合实现 Q/K 分块 INT8 量化（K 先减去 per-head 均值，scale 公式 `max/127 + 1e-7`），调用上游低层内核
    `qk_int8_sv_b16_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold`（INT8 Q/K + BF16 V，`pvthreshd=50`）；
  - 序列长度 < 128 仍走 SDPA 回退。
- 接线修改：
  - `turbodiffusion/h3/attention.py`：新后端分派；
  - `turbodiffusion/h3/dit/processor.py`：后端白名单；
  - `turbodiffusion/h3/request/{qb_bind,op_hnd,x3_proj_post}.py`：融合请求路径的 backend 门控；
  - `turbodiffusion/h3/request/optimized.py`：新后端跳过旧 `explicit`/Combine 挂接与旧 dispatch 计数断言；
  - `turbodiffusion/inference/h3_i2va_resident.py`：`RESIDENT_ATTN_BACKEND` 在 fast 请求路径下同样生效。

### 验证结果

- 单元/回归测试：
  - `tests/test_h3_attention.py`：`13 passed, 2 skipped`（45 subtests）；开启 `H3_TEST_DTK_SPARGE=1` 的 GPU 用例 `1 passed`（4 subtests）。
  - `tests/test_h3_runtime.py`：`22 passed, 2 skipped`（9 subtests）。
  - `tests/test_h3_i2va_infer.py` + `tests/test_h3_streaming.py`：`10 passed`。
  - `torchrun --standalone --nproc_per_node=8 tests/h3_sequence_parallel_check.py`：`PASS`。
- 算子精度（随机 BF16，L=1024，H3 mask）：
  - 新后端 vs mask 后 FP32 SDPA 参考：relative L2 `0.01348`；
  - 旧 `sparge_attn_int8_fp16`：`0.01115`；`bw_sparse_hip`：`0.00221`；
  - 新后端 vs 旧 `sparge_attn_int8_fp16`：relative L2 `0.01743`。
- 单卡耗时（H=7，L=38784，真实 H3 SP8 形状）：
  - `spargeattn_gfx936` 14.0 ms，`sparge_attn_int8_fp16` 13.5 ms，`sparge_attn` 27.5 ms，`bw_sparse_hip` 29.3 ms；
  - Triton 量化改造后准备阶段（mask+量化+LUT）约 0.85 ms。
- 8 卡端到端（`RESIDENT_EXPORT_MODE=stream H3_PORT_ENABLE=1 RESIDENT_ATTN_BACKEND=spargeattn_gfx936`，每个时长 1 次 warmup + 1 次正式请求）：

| Duration | 新后端 wall | 新后端 DiT | humming-das 基线 wall | 基线 DiT |
|---:|---:|---:|---:|---:|
| 5 s | 5.781 s | 3.715 s | 5.765 s | 3.685 s |
| 10 s | 12.384 s | 9.541 s | 12.492 s | 9.626 s |
| 15 s | 22.954 s | 19.284 s | 21.973 s | 18.167 s |

- 端到端输出与基线视频对比（RGB 逐帧）：5 s PSNR 24.33 dB，10 s 13.32 dB，15 s 18.87 dB；非逐位一致，符合量化/内核差异预期；10 s 基线遗留的 ghosting 问题未在本分支处理。

### 后续事项

1. 15 s 的 1.1 s DiT 差异目前只有 1 次样本（基线为 3 次中位数），需 repeats≥3 复测确认；同时可进一步用 Combine/上游融合 prep 降低选块与量化开销。
2. 评估是否把上游仓库作为容器镜像依赖正式安装，而非按路径加载 `_qattn*.so`；新容器需重新构建扩展。
3. 可选扩展：支持上游 `int8`（INT8 PV）precision 模式、varlen 路径以及把新后端加入 SP8 数值回归脚本。
4. 针对已知 10 s ghosting/精度问题，可基于本分支与 `feature/bw1000-gfx936-humming-das` 做逐层/逐算子对比。


## 8. 双 precision 性能测试记录（2026-12-26）

在 `feature/bw1000-gfx936-spargeattn` 上新增 `int8`（INT8 QK + INT8 PV）支持：
`turbodiffusion/h3/sparse/dtk_spargeattn.py` 通过 `H3_SPARGEATTN_PRECISION`
选择 `int8_bf16`（默认）或 `int8`，后者用 Triton 将 V 按 64-token 块打包为
`[B,Hkv,kv_blocks,D,64]` INT8 并调用上游
`qk_int8_sv_int8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold`。
`optimized.py` 的结果 `precision` 字段同步反映该环境变量。

### 单卡算子（H=7，L=38784，H3 mask，含量化/LUT 准备）

| Precision | forward 耗时 | vs mask FP32 参考 relative L2（L=1024） |
|---|---:|---:|
| `int8_bf16` | 9.13 ms | 0.0133 |
| `int8` | 13.23 ms（V 打包约 0.29 ms） | 0.0184 |

### 8 卡端到端（5/10/15 s，1 warmup + 3 正式请求中位数）

环境：`RESIDENT_EXPORT_MODE=stream H3_PORT_ENABLE=1 RESIDENT_ATTN_BACKEND=spargeattn_gfx936`。

| 版本 / 精度 | 5 s wall / DiT | 10 s wall / DiT | 15 s wall / DiT |
|---|---:|---:|---:|
| humming-das 基线（旧 INT8 QK+INT8 PV） | 5.765 / 3.685 s | 12.492 / 9.626 s | 21.973 / 18.167 s |
| spargeattn `int8_bf16` | 5.784 / 3.712 s | 12.376 / 9.531 s | 22.992 / 19.282 s |
| spargeattn `int8` | 7.958 / 5.889 s | 19.940 / 17.110 s | 38.104 / 34.397 s |

结果目录：
- `/workspace/test-output/spargeattn-int8bf16-perf-1226`
- `/workspace/test-output/spargeattn-int8pv-perf-1226`

结论与后续优化方向：
- `int8_bf16` 在 5/10 s 与基线持平（10 s 略快），15 s DiT 慢约 1.1 s（+6%）；`int8` 明显更慢（DiT +60%~+89%），当前 explicit-mask 适配不建议默认使用 `int8`。
- `int8` 慢的原因：当前显式 mask 适配使用上游低层 standalone int8 内核（非 `smooth_v` 融合路径），V 还需额外 Triton 量化打包；后续可在 `spargeattn` 侧补充 gfx936 的显式 LUT block-sparse 入口，复用其 fused stage1 prep / `smooth_v` 路径，或让新后端接入请求路径的 Combine 融合 pooling。
- 15 s 下 `int8_bf16` 相对旧后端的约 1.1 s 差距仍需在优化后复测确认。


## 9. 2026-12-26 性能优化与复测

针对第 8 节 `int8_bf16` 15s 偏慢和 `int8` 大幅退化，定位并修复：

- **单卡微基准（H=7，H3 mask，含选块/LUT 的 `attention_fn` 全路径）**
  - 旧路径准备阶段在 15s 时约 5.67 ms/次（`get_block_map` 1.97 + `k.float().mean` 1.00 + Q/K 量化 1.07 + `_mask_to_lut` 1.76），旧 `Combine` 约 1.53 ms/次；
  - 旧独立 `int8` 主 kernel 85 ms（15s），慢于 `int8_bf16` 56 ms，原因是 standalone 入口未走 SmoothV/U8 路径且 kernel 内部重复 repack K/V、多 kernel 编排。
- **spargeattn（`csrc/qattn`）**：新增显式 LUT 融合入口
  - `spas_sage2_int8_bf16_block_sparse_gfx936`、`spas_sage2_int8_block_sparse_gfx936`：复用上游 stage1 prep（smooth_k、Q/K/V 预打包、SmoothV/U8）与主注意力 kernel，跳过内部 `dispatch_sparge_select_lut` / `pack_key_value` / `repack_int8_kv`，直接消费 H3 的 delta LUT、counts 和 `pvthreshd=50`。
- **TurboDiffusion 适配层**
  - `turbodiffusion/h3/sparse/dtk_spargeattn.py`：检测到新入口时直接调用；`_mask_to_lut_fast` 用两个 Triton kernel（非原地，避免 aliasing 冒险）替换 torch `sort/where` 构造 LUT；阈值 tensor 按 (device, heads, value) 缓存。
  - `turbodiffusion/h3/attention.py`：保持调用 `pooling.get_block_map`，保留请求路径的 `Select` 插桩与融合池化（`centered_pool`）。

### 单卡结果（`attention_fn` 全路径，含选块/LUT）

| L | `spargeattn_gfx936` int8_bf16 | `spargeattn_gfx936` int8 | 旧 `sparge_attn_int8_pv` |
|---:|---:|---:|---:|
| 38784 | 9.40 ms | 8.18 ms | 11.55 ms |
| 110124 | 60.32 ms | 55.77 ms | 69.89 ms |

### 数值（L=1024，H3 mask，相对 FP32 SDPA relL2）

| precision | 优化前 | 优化后 |
|---|---:|---:|
| `int8_bf16` | 0.01329 | 0.01337 |
| `int8` | 0.01814 | 0.02648 |

`int8` 数值偏差变大（SmoothV/U8 + pvthreshd=50 路径），精度/画质需人工验收。

### 8 卡 E2E（5/10/15s，1 warmup + 3 请求中位数）

环境：`RESIDENT_EXPORT_MODE=stream H3_PORT_ENABLE=1 RESIDENT_ATTN_BACKEND=spargeattn_gfx936`（`int8` 另加 `H3_SPARGEATTN_PRECISION=int8`）。

| 版本 / 精度 | 5 s wall / DiT | 10 s wall / DiT | 15 s wall / DiT |
|---|---:|---:|---:|
| humming-das 基线 | 5.765 / 3.685 s | 12.492 / 9.626 s | 21.973 / 18.167 s |
| spargeattn `int8_bf16`（优化前） | 5.784 / 3.712 s | 12.376 / 9.531 s | 22.992 / 19.282 s |
| spargeattn `int8`（优化前） | 7.958 / 5.889 s | 19.940 / 17.110 s | 38.104 / 34.397 s |
| **spargeattn `int8_bf16`（优化后）** | **5.563 / 3.503 s** | **11.814 / 9.023 s** | **21.890 / 18.212 s** |
| **spargeattn `int8`（优化后）** | **5.308 / 3.223 s** | **10.768 / 7.964 s** | **18.856 / 15.060 s** |

结果目录：
- `/workspace/test-output/spargeattn-opt-int8bf16-3r-1226`
- `/workspace/test-output/spargeattn-opt-int8-3r-1226`

单元测试：`H3_TEST_DTK_SPARGE=1 pytest tests/test_h3_attention.py tests/test_h3_runtime.py` → 36 passed, 3 skipped, 58 subtests passed。


## 10. 当前工作区状态（2026-12-26 记录）

- 分支/HEAD：
  - `TurboDiffusion`：`feature/bw1000-gfx936-spargeattn` @ `f9102b6`；已提交改动之外，工作区有未提交文件：`turbodiffusion/h3/sparse/dtk_spargeattn.py`、`docs/spargeattn_backend_plan.md`。
  - `spargeattn`：`develop` @ `4520870`；工作区未提交修改：`csrc/qattn/attn_cuda.h`、`pybind.cpp`、`qk_int8_sv_b16_cuda_gfx936.cu`、`qk_int8_sv_int8_cuda_gfx936.cu`。另有 aicc 构建生成的未跟踪文件（`dtk_arch_hip.h`、`*_hip_gfx936.hip`、`*_hip_gfx938.hip`、`varlen_gfx936_hip.cpp`），不属于源码改动、不要提交。
- 已编译产物：容器 `lyl_turbodiffusion_verify_1224` 内 `/workspace/spargeattn/spas_sage_attn/_qattn*.so` 已包含两个新入口。
- 原因结论：适配层原先调用的 standalone 入口不复用融合 prep，内部重复 repack K/V 并多 kernel 编排；`int8` 还无法进入上游 `smooth_v + value_is_u8` 快路径。新增入口复用上游 stage1 prep + 主 kernel，跳过内部选块/repack，直接消费 H3 显式 LUT/counts 与 `pvthreshd=50`。
- 验证：`H3_TEST_DTK_SPARGE=1 pytest tests/test_h3_attention.py tests/test_h3_runtime.py` → 36 passed, 3 skipped, 58 subtests；8 卡 E2E 结果见第 9 节。
- 未完成：改动尚未 commit；`int8` 精度偏差变大需人工画质验收；`int8_bf16` 15s 与旧 1216 int8 仍差 +1.65s（对自身 1216 bf16 已快 0.71s）。
