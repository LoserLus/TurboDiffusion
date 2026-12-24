# SpargeAttn 0.1.0 · BW1000 适配

适用设备为 BW1000（gfx936）。以 [SpargeAttn 上游 ae5b629](https://github.com/thu-ml/SpargeAttn/tree/ae5b629ebb41e41f86b3ea2ab5a3283f13ac151a) 为接口基准，使用 Triton/HIP 实现推理前向。发行包版本沿用上游该提交的 `0.1.0`，交付目录用上游提交号标识。上游包入口的 5 个函数都可从 `spas_sage_attn` 或 `spas_sage_attn.core` 导入。

| 入口 | 实现 |
|---|---|
| `block_sparse_sage2_attn_cuda` | 使用显式 128×64 块掩码。固定掩码可通过 `prepare_block_mask` 预打包。 |
| `spas_sage2_attn_meansim_topk_cuda` | Mean-similarity 筛选与 Top-k，支持单独指定 CDF。 |
| `spas_sage2_attn_meansim_cuda` | Mean-similarity 筛选与 CDF，保留上游参数顺序和 CDF 默认值。 |
| `spas_sage_attn_meansim_cuda` | SageAttention v1 CDF 兼容入口，复用同一 BW1000 浮点后端。 |
| `spas_sage_attn_meansim_topk_cuda` | SageAttention v1 Top-k 兼容入口，复用同一 BW1000 浮点后端。 |

Q/K/V 使用 BF16 或 FP16，head dim 支持 64/128。输入布局为 `HND`（`[B,H,N,D]`）或 `NHD`（`[B,N,H,D]`）。支持批量、MHA 和 GQA/MQA。GQA 中 Q 头数必须是 K/V 头数的整数倍，每一组相邻的 Q 头直接使用一个 K/V 头。显式掩码为 bool 或整数，形状 `[B,Hq,ceil(Nq/128),ceil(Nk/64)]`，非零表示保留。按头的 Top-k、CDF、相似度和 PV 阈值均使用 Q 的头顺序。非因果模式支持不同的 Q/KV 长度，因果模式要求等长。全屏蔽查询返回零。输出默认与 Q 同 dtype，可显式指定 `output_dtype`。

`pvthreshd=50` 走原有精度路径，计算所有入选块。给出小于 50 的非负阈值可启用近似 PV 跳过，支持按头设置的 tensor。BW1000 按 query tile 判断所有有效行的块分数是否低于当前最大值，阈值单位为以 2 为底的 softmax 分数。启用后可能改变输出，具体阈值应以真实输入的质量对照为准。`return_sparsity=True` 报告 QK 选块的稀疏率，包含一次设备同步。

本包的两代入口共用 BF16/FP16 点积和 FP32 softmax。上游 `_qattn` 与 `_fused` 扩展的 INT8/FP8 内核、其私有张量布局和接口属于独立移植工作。当前覆盖前向推理，任意逐 token 掩码、训练反向及非零 dropout 会明确报错。

## 安装和调用

使用已有海光 PyTorch 和 Triton 的容器。建议装到独立目标目录，以免覆盖环境中的同名 NVIDIA 包。

```bash
python3 -m pip install --no-deps --no-index --target /tmp/sparge-bw1000-generic dist/generic-20261210/spargeattn_bw1000-0.1.0-py3-none-any.whl
export PYTHONPATH="/tmp/sparge-bw1000-generic${PYTHONPATH:+:$PYTHONPATH}"
```

```python
from spas_sage_attn import (
    block_sparse_sage2_attn_cuda,
    prepare_block_mask,
    spas_sage2_attn_meansim_cuda,
)

out = spas_sage2_attn_meansim_cuda(q, k, v, cdfthreshd=0.9)
plan = prepare_block_mask(mask)
out = block_sparse_sage2_attn_cuda(q, k, v, mask_id=plan)
```

更新固定掩码后重新生成 `plan`，跨流使用遵照 PyTorch 的同步规则。

连续 HND、连续 NHD 和布局匹配的交错 QKV 可在均值池化内完成 K 中心化，保留原输入 dtype 的舍入。其他步幅沿用物化中心化 K 的路径。CDF 沿用原来的稳定排序和 FP32 概率累计，在最多 1024 个 KV 块时融合后续筛选及压紧。标量 Top-k 或 CDF 设为 1 时直接计算全部因果允许的块。D=64 的非因果长序列在关闭 PV 跳过时使用 128 行 query tile。算子前向保持原来的 BF16/FP16 计算路径。

## 单卡校准与阈值存取

`spas_sage_attn.autotune` 中的 `SparseAttentionMeansim` 支持 `tune_mode=True` 或上游 `TUNE_MODE` 环境变量，逐 head 对真实 Q/K/V 运行串行校准。校准请求返回 dense 结果。校准模式在 QK 误差满足标准的候选中优先保留实测较稀疏的配置，可选 `tune_pv=True` 搜索 PV 阈值。连续送入多组同形状样本时，只有通过所有已测样本的候选才能保留。没有候选满足误差条件的头使用全量 attention。

`extract_sparse_attention_state_dict` / `load_sparse_attention_state_dict` 可以导出和恢复同名的 5 个校准张量。本次验证了 BW1000 保存和重载的输出一致性。NVIDIA 校准文件可以按相同字段加载，量化格式、分块及 PV 判断粒度会影响其精度与收益，建议在实际部署后端重新校准。单卡验证覆盖串行流程，多 GPU 分发、模型脚本整图和整段视频验证属于单独工作。

```python
from spas_sage_attn.autotune import SparseAttentionMeansim

attn = SparseAttentionMeansim(tune_pv=True).to(q.device)
attn(q, k, v, tune_mode=True)
out = attn(q, k, v)
```

## 在 BW1000 上复验

验证环境为 `a12r1n08` 的海光 SGLang 0.5.23 / DTK 26.04.1 镜像、PyTorch 2.11.0、HIP 6.3.26113、Triton 3.6.0。脚本根据 PCI 地址挂载选定卡并检查空闲显存。

```bash
GPU=7 bash run-on-node.sh -u validate.py
GPU=7 bash run-on-node.sh -u validate_compat.py
GPU=7 bash run-on-node.sh -u benchmark.py --output /tmp/benchmark.json
GPU=7 bash run-on-node.sh -u generic_validation.py --with-gqa --bench
```

原始微基准使用同卡 BF16 随机张量，batch 1，非因果注意力。GPU event 计时，预热后每组 35 次，取三组均值的中位数。默认 PV 关闭。本轮覆盖真实激活、批量、GQA 和非方形输入，详见 [性能与通用性复测](GENERIC_BW1000.md)。
