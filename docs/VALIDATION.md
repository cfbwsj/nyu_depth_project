# 本机验收记录 · 2026-12-03

本记录对应重构后的真实模型与原始分辨率数据。它不代表复现论文最佳成绩。

## 环境与一致性

- RTX 4090 D 24 GB；Python 3.12.3；PyTorch 2.9.1+cu126；Transformers 4.57.3。
- Base 与 Large 官方权重均锁定 commit，权重 SHA256 及配置 Git blob 哈希已核对。
- Base 封装与独立官方 Transformers 模型同图比较：预处理完全一致、工作分辨率预测最大差值 0.0。
- 真实数据 715/80/654 配对、毫米转米单位、原始分辨率有效像素检查通过。
- 30 项离线测试通过，包含真实微型 Transformers 的训练/续训/评测/推理、模型冻结、指标与尾批累积梯度回归检查。
- pip check 无冲突；shell 语法和 git diff whitespace 检查通过。
- 旧 runs/outputs/logs 已删除；当前 artifacts/verification 是重构产生的新验收证据。

## 验证集效果（80 张）

| 模型 | RMSE (m) ↓ | AbsRel ↓ | δ1 ↑ |
|---|---:|---:|---:|
| Base 官方预训练 | 0.6703 | 0.2151 | 66.58% |
| Base 预测头微调 3 轮 | 0.3812 | 0.1031 | 91.72% |
| Large 官方预训练 | 0.6611 | 0.2144 | 69.09% |
| Large 预测头微调 3 轮 | 0.3376 | 0.0941 | 92.19% |

所有新结果均使用 native 480×640 GT、Eigen crop、逐图平均、预测截断 0.1–10 m、无尺度对齐、无 TTA、FP32 验证。不得把这些数值直接与旧项目 240×320/global RMSE 相除当作提升比例。

微调实验使用相同 seed=42、715 train/80 val、batch=2、accumulation=4、head LR=1e-5、weight_decay=1e-4、BF16，仅训练 DPT neck/head，保留 epoch0 最佳候选。每组只跑3轮用于验证方案；它们是单随机种子的短程结果，不是充分收敛、跨场景或多种子结论。上述三轮选型阶段未计算 test；之后固定epoch18权重的最终测试结果见[README](../README.md)。

## GPU 短测

| 模型 | batch=1 模型延迟 (ms) | 单图吞吐 (图/s) | batch=2 head 训练步峰值已分配显存 (GiB) |
|---|---:|---:|---:|
| Base | 13.37 | 74.8 | 1.14 |
| Large | 30.34 | 33.0 | 2.69 |

输入 518×686，BF16；2次预热后5次采样，CUDA同步，报告中位数。计时包含模型与恢复原图尺寸，排除磁盘读取/CPU预处理/图表导出。显存是 PyTorch max_memory_allocated，不是 nvidia-smi 总占用。单步显存不应被当作任意 batch/分辨率/全训练过程的容量保证。

Base 的可选 full 模式也完成了真实 batch=2 参数更新，峰值已分配显存 2.72 GiB。Large full 模式未单独测量；Large 当前推荐 head 模式。

## 证据与复现

- `artifacts/verification/checks/`：pytest、数据校验、依赖快照、官方实现一致性。
- `artifacts/verification/benchmark_{base,large}/benchmark.json`：速度、显存与参数更新证据。
- `artifacts/verification/{base,large}_head_pilot/`：config、baseline_val、history、best/last 权重。
- `artifacts/verification/{base,large}_head_pilot_val/`：完整复评指标、逐图 CSV、深度对比、米制 NPY 与 PLY。
- `checkpoints/dav2-indoor-{base,large}/provenance.json`：来源、revision、许可和完整性哈希。

下载时遇到代理侧 DNS 异常，通过经核实的官方 CloudFront IP 做任务内连接修正完成，实际文件下载使用正常 TLS 校验；未修改默认下载器或全局证书设置。现有模型可通过下载脚本完全离线复验。

## 当前20轮发布结果

训练完成20轮，验证最优为epoch18：RMSE 0.304683 m、AbsRel 0.081455、δ1 94.5028%。该权重在654张test上一次评估得到RMSE 0.307909 m、MAE 0.220043 m、AbsRel 0.081560、δ1 94.8705%。此前三轮结果为选型历史；当前本地pilot目录已续训至20轮。可提交的结果与训练历史在 `reports/`，图表在 `docs/assets/`。
