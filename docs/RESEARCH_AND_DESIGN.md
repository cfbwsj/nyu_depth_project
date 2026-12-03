# NYU Depth V2：研究依据与重构设计

核查日期：2026-12-03。本文区分论文公布的性能、公开权重的实际用途，以及本项目的实现选择。论文数字不是本机实测成绩，也不构成新项目的精度保证。

## 1. 已核实的前沿结果

对单张 RGB 输入、输出米制深度的任务，以下公开结果可作为能力参考。检索不能证明覆盖截至今日的全部工作，因此不把其中任何一个数字宣称为绝对排行榜第一。

| 方法与设置 | NYU RMSE ↓（m） | AbsRel ↓ | δ1 ↑ | 来源 |
| --- | ---: | ---: | ---: | --- |
| UniDepthV2-L，NYU 域内微调 | 0.180 | 0.0468 | 98.8% | [原论文 Table V](https://arxiv.org/html/2502.20110v2) |
| Metric3Dv2-L，NYU 域内结果 | 0.183 | 0.047 | 98.9% | [官方仓库 Metric Depth 表](https://github.com/YvanYin/Metric3D) |
| Depth Anything V2 ViT-B 编码器 + ZoeDepth 流程，NYU 微调 | 0.228 | 0.063 | 97.7% | [原论文 Table 4(a)、§7.3](https://arxiv.org/html/2406.09414v2) |
| Depth Anything V2 ViT-L 编码器 + ZoeDepth 流程，NYU 微调 | 0.206 | 0.056 | 98.4% | [原论文 Table 4(a)、§7.3](https://arxiv.org/html/2406.09414v2) |
| DA3-Metric，论文跨数据集 metric 比较设置 | 未列出 | 0.070 | 96.3% | [原论文 Table 11](https://arxiv.org/html/2511.10647v1) |

`δ1` 是满足 `max(pred/gt, gt/pred) < 1.25` 的有效像素比例；AbsRel 为 `mean(abs(pred-gt)/gt)`。这些指标必须与分辨率、裁剪、深度范围、尺度对齐和聚合方式一起解释。

**表中 DA-V2 的 NYU 微调成绩不属于本项目下载的 Hypersim 权重。** 原论文 §7.3 通过 ZoeDepth 流程报告域内分数；官方另外发布的是采用 DPT 回归头、在 Hypersim / Virtual KITTI 合成数据上微调的室内/室外模型。二者不能混称。[官方 metric 模型说明](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth)

UniDepthV2 的表格明确属于 NYU 训练/微调设置，不能把其 0.180 m 当作任意公开通用 checkpoint 的零样本保证。该论文附近的协议说明也不足以证明与本项目逐项相同的裁剪、插值和实现细节。Metric3D 官方表还区分 metric 与 affine-invariant depth；不能把带尺度对齐的结果填入无尺度对齐的米制评估表。

DA3 是较新的通用视觉几何模型，但其论文同一比较表中的 NYU 指标并未优于所有 UniDepth 变体；“更新”不能直接解释为“NYU 更准确”。2026 年的 [MetricAnything](https://arxiv.org/html/2601.22054v2) 涉及深度补全、超分辨率与纯单目蒸馏等不同任务，其 NYU 的 sparse-depth 表使用额外深度提示，不能作为本项目纯 RGB 任务的分数引用。

旧项目在缩小的 240×320 真值上按全局像素聚合计算指标；新项目保留原始真值并按图平均。**旧分数、新分数、论文分数不应直接计算提升倍率。** 模型对比必须重新使用同一数据清单和同一评测协议。

## 2. 为什么选择预训练 DA-V2 Metric Indoor

旧方案用 715 张图从零训练轻量残差编码器，既缺少大规模视觉先验，又容易把训练集的局部规律当成深度线索。重构把已有预训练能力作为起点，再用本地数据进行有限的域适配。

默认模型采用 `depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf`：DINOv2 ViT-L 编码器、多尺度 DPT 解码器、米制深度输出，共约 335.3M 参数，官方 safetensors 约 1.34 GB。97.5M 参数的 Base 保留为速度优先选项。Large 在相同三轮本机适配中取得更低验证 RMSE，且显存充足，因此作为质量优先默认；不声称它达到上表的 NYU 专门训练分数。[官方 Large 模型卡](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf)、[官方 Base 模型卡](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf)

预训练数据来源分两层：DA-V2 系列先通过合成深度教师与大规模真实图像伪标签获得通用表示；本项目的室内 metric 权重进一步在 Hypersim 合成室内数据上适配。它并非只用本项目的 715 张图训练，也不是官方 NYU 专门微调权重。公开声明的预训练来源不等于已经逐文件审计全部网络图像；本项目应保留模型 ID、不可变 revision、配置和许可证，明确这条来源链。[DA-V2 数据与方法说明](https://arxiv.org/html/2406.09414v2)

Base/Large 权重遵循 **CC-BY-NC-4.0**；Small 为 Apache-2.0。代码依赖、模型权重和 NYU 数据各自的授权不能互相替代。[官方许可证说明](https://github.com/DepthAnything/Depth-Anything-V2#license)

未把 DA3/UniDepthV2 作为默认依赖的原因是集成复杂度：DA3 官方依赖包含 xformers、Open3D、e3nn、pycolmap 等；UniDepth 提供相机预测分支，并说明 xformers 的 CUDA 兼容事项和可选 KNN 编译。它们适合后续作为独立对照，不是本次可维护训练入口的必需项。[DA3 依赖](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/pyproject.toml)、[UniDepth 安装说明](https://github.com/lpiccinelli-eth/UniDepth)

## 3. 模型与预处理约束

模型加载、训练和推理共享同一个 `MetricDepthModel` 模块。权重下载属于显式准备步骤，运行阶段只加载本地文件，拒绝把缺失权重静默替换为随机初始化。

- 输入使用权重自带的 RGB / ImageNet normalization，保持长宽比，工作尺寸满足 ViT patch size 14 的倍数；518 是模型的常用处理尺寸，不表示把所有图像强行拉伸成正方形。
- 使用 Transformers 的处理器，并记录其配置与依赖版本。官方提醒 Pillow 与原始 OpenCV 的插值行为存在差异，因此不宣称逐位复现原仓库输出。[原仓库使用说明](https://github.com/DepthAnything/Depth-Anything-V2#usage)
- **室内权重的 `max_depth=20` 必须保留。** 模型内部为 sigmoid 输出乘以 20 米；为迁就 NYU 的 10 米评测上限而改成 10，会直接改变预训练输出尺度。评测范围与模型输出范围是两个独立参数。[官方 metric 示例](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth#use-our-models)
- 微调默认冻结编码器，只训练 DPT neck/head；冻结的编码器保持 eval 模式。全量微调提供独立选项，并采用较低的编码器学习率。
- 默认监督组合为逐图 SILog、米制 L1 和多尺度深度梯度匹配。梯度项鼓励真实深度边界，不再仅用惩罚深度差分的平滑项压制边界；所有项以有效监督掩码计算。当前权重为 `SILog + 0.1 * L1 + 0.5 * gradient`，属于待验证超参数，不是已证明最优的论文复现。

微调前先评估未微调 checkpoint，并将其视为可保留的候选。训练不应因为执行了更多轮就自动替换掉更好的预训练结果。最佳权重和早停依据验证集指标，不依据测试集图像或测试分数。

## 4. 本机容量与运行策略

已识别硬件为 NVIDIA GeForce RTX 4090 D，显存约 24 GB；主机约 62 GiB 内存、32 个逻辑 CPU。已有 Python 3.12 虚拟环境与 CUDA 版 PyTorch 可作为环境基础。这些是硬件/环境信息，不是新模型的性能实测。

默认 Large、冻结编码器、batch=2、BF16，并通过4步梯度累积形成通常为8的有效 batch。本机已实测该组合可完成真实参数更新；Base 可用于速度优先任务。增加分辨率或切换 Large 全量微调时须另测显存，不能将不同分辨率、精度和训练模式混成一个速度数字。

正式训练前应记录：GPU 型号、有效输入尺寸、精度、推理延迟、峰值显存、一次真实数据反向更新是否成功。CPU 数据读取工作进程数保持适中，不因有 32 个逻辑核就全部占满。若涉及本机 ROS 工作区构建，仍遵循 `catkin_make` 且并行不超过 `-j8` 的本地政策。

本机 benchmark 和正式训练成绩由实际运行生成；本文不填写预估 FPS、未测的显存占用或预期能达到的 RMSE。

## 5. 数据划分与评测设计

保留已下载的 NYU Depth V2 labeled PNG 数据、既有 `splits.json` 和划分指纹：795 张 source-train 在 seed=42 下分为 **715 train / 80 val**，654 张 source-val 作为最终 test。内部验证为图像随机划分，**不保证场景隔离**。本次重构不通过重新随机划分获得更好分数。

这也不是常见论文的大规模 NYU 训练流程：核查当日，官方 [ZoeDepth 训练清单](https://raw.githubusercontent.com/isl-org/ZoeDepth/main/train_test_inputs/nyudepthv2_train_files_with_gt.txt) 与 [Depth Anything V1 metric 训练清单](https://raw.githubusercontent.com/LiheYoung/Depth-Anything/main/metric_depth/train_test_inputs/nyudepthv2_train_files_with_gt.txt) 各含 **24,231 条 RGB/同步深度配对**，其 NYU 配置直接引用这些文件。DA-V2 §7.3 说明沿用 V1 / ZoeDepth 流程，但未单列该表实验的训练帧数；UniDepthV2 0.180 m 对应的 NYU 微调帧数在本次核查中也未得到确认。因此不能把两篇论文的分数描述为“仅用本项目 715 张图即可复现”，也不能把其训练量擅自写成 795 或 50K。[ZoeDepth 配置](https://github.com/isl-org/ZoeDepth/blob/main/zoedepth/utils/config.py)、[DA-V2 方法说明](https://arxiv.org/html/2406.09414v2)

ZoeDepth 原论文 §4.3 还明确采用左右翻转预测平均、原始真值分辨率以及室内 10 米上限；本项目是否使用翻转增强必须单独记录，不能只凭“Eigen crop”相同就认定完整复现论文协议。[ZoeDepth 评测说明](https://arxiv.org/html/2302.12288v1)

训练过程中只读取 train/val；test 用于配置确定后的最终报告，不能参与早停、选 checkpoint 或反复调参。预训练来源与本地微调样本数量必须在报告中分开写。

新的评测协议为：

1. RGB 由模型处理器转换为工作分辨率；保持原始深度真值，不先把真值降到模型输入大小。
2. 预测插值回真值分辨率，NYU labeled PNG 通常为 480×640；只改变预测网格，不做中值尺度或最小二乘尺度对齐。
3. 采用原尺寸 Eigen crop：`y=[45,471)`、`x=[41,601)`；有效真值为有限值且 `0.1 < depth <= 10 m`。
4. 对有效像素的非有限预测直接报错；有限预测裁到 `[0.1, 10] m` 后计算指标。
5. 主指标 `rmse`、`abs_rel`、`delta1` 等按每张有效图像计算后平均；`global_rmse` 另行保存为全局像素加权诊断，不与主指标同名。
6. 保存分辨率、crop、插值、clamp、聚合方式、模型来源、测试增强状态和实际样本数。没有有效深度的图像不能悄悄记成完美误差。

数据路径配对与文件可读性检查能发现格式和清单错误，但不能独自证明全部 RGB/深度标定无误。若新基线异常，先检查对齐、单位、处理器和尺度，不先用测试集挑一套能掩盖问题的评测方式。

## 6. 验收与结果边界

重构完成的最低验收包括：有效/无效像素的损失与梯度、逐图指标的 batch 不变性、相同源权重的恢复、冻结策略、断点续训与数据指纹、数据配对检查，以及本机真实图像的推理和至少一次训练更新。

单元测试或微型夹具通过只能证明程序契约；真实模型的 validation 结果证明该配置在这 80 张图上的表现；最终 test 结果才用于固定配置的独立测试报告。三者不能互相替代。实际命令、已完成检查和本机 benchmark 见 [项目 README](../README.md) 与本次运行生成的记录。

## 本机实测后的最终选型

2026-12-03 已完成 Base/Large 相同 seed、相同 715/80 划分、相同3轮预测头微调：
Base 验证 RMSE=0.3812 m，Large=0.3376 m；Large batch=2 head 训练步峰值已分配显存约2.69 GiB，单图 BF16 模型延迟约30.34 ms（不含I/O）。据此将 **Large 设为质量优先默认，Base 保留为速度优先选项**。完整协议、限制和证据见 [本机验收](VALIDATION.md)。当前发布版的20轮训练与epoch18最终测试结果见[README](../README.md)。
