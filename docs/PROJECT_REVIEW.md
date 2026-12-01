# NYU Depth 项目代码与说明检查报告

检查日期：2026 年 12 月 1 日。检查对象为本地 `nyu_depth_project` 的源代码、脚本、依赖、测试和项目说明。

## 一 完整性结论

原项目已经具备“RGB/深度配对 → 训练 → 最佳验证权重 → 测试评估 → 单图深度和点云导出”的核心闭环，可作为课程实验代码基础。原说明缺少完整建仓、云端登录拉取、运行排错、断点续训和结果回收步骤；一些实现边界也没有说明。当前已补齐操作教程并修正下面列出的可确认问题。

项目仍不能被称为“已经完成真实实验的研究项目”：真实 NYU 数据下载与完整 GPU 训练、真实对比指标和报告需在目标服务器完成。本次临时夹具的通过只验证程序链路，不能证明泛化能力、精度提升或云端硬件兼容性。

## 二 代码检查与修复

| 原问题 | 影响 | 当前处理 |
| --- | --- | --- |
| history.csv 训练全部结束后才保存，无 last.pt | 中断后丢训练记录，不能恢复优化器状态 | 每 epoch 写历史和 last.pt，增加 --resume，保留最佳权重 |
| 同一 --out 可被重新训练覆盖 | 易混淆实验配置和权重 | 已有训练记录的目录需显式续训或换新目录 |
| 全无有效像素时指标返回 0 | 可能把坏数据误当作完美 RMSE | 抛出明确错误；有效像素处预测非有限数也报错 |
| 半精度预测直接参与 SILog 计算 | AMP 下对数和归约存在数值风险 | 主要损失计算转 float32，训练检测非有限损失 |
| prepare 接受 .npy，Dataset 用 PIL 打开 | 准备阶段通过，训练时才报错 | 限定受支持的毫米 PNG；读取器检查位深、通道和配对尺寸 |
| 缺少数据质量入口 | 错误数据量、重复路径、无有效深度难定位 | 新增 check_data.py，支持官方数量检查 |
| 对比脚本评估未继承 batch size/workers | 降低训练显存后评估仍可能 OOM | 训练与评估共用 batch size/workers，并固定数据绝对路径 |
| curl 续传失败直接退出 | 不支持 Range 时无法自动继续 | 增加续传失败后完整下载回退 |
| 无 Shell 换行约定 | Windows 推送后 Linux 可能出现 CRLF 错误 | .gitattributes 明确 .sh 为 LF |
| 测试依赖和完整自检入口缺失 | 无法快速区分环境错误与真实训练错误 | requirements-dev.txt、补充单元测试和 smoke_test.py |
| torch>=2.1 搭配 numpy<3 范围过宽 | 老 PyTorch wheel 可能不兼容 NumPy 2 | 将 NumPy 范围限定为 >=1.24,<2 |

加载本项目保存的检查点使用 `weights_only=True`；推理恢复 checkpoint 的最小/最大深度。`metrics.json` 新增输入尺寸、有效深度范围和汇总方式，便于复核实验条件。

断点续训恢复模型、AdamW、ReduceLROnPlateau、AMP scaler 和历史；检查模型、损失、分辨率、种子、batch size、学习率、weight decay 和 splits.json 内容哈希一致。只按 epoch 恢复，不承诺随机增强或批次顺序逐位复现。重新生成含不同元数据的 splits.json 会导致哈希检查失败，应保留原文件。

## 三 项目描述是否准确

### 模型

- U-Net：基础通道数 16，四次最大池化，卷积块使用 BatchNorm/ReLU，双线性上采样加跳跃连接。
- ResUNet：自定义轻量残差编码器，通道为 16/32/64/128，四阶段各两个 BasicBlock，配合 U-Net 解码器；从头训练。
- 它不是 torchvision 标准 ResNet-18，也没有 ImageNet 预训练；“改进”是实验设计，不代表已证明效果更好。
- 输出函数为 `0.1 + sigmoid(logits) * (max_depth - 0.1)`。默认深度范围 0.1–10 m。

### 数据和损失

正式训练只使用发布方 labeled PNG；RGB 除以 255，图像双线性缩放，深度最近邻缩放。训练增强为随机水平翻转和亮度变化。有效监督像素：`isfinite(depth) and 0.1 < depth <= max_depth`。

默认内部划分 715/80，加上 654 张独立测试。内部验证按图像随机抽样，不是场景级隔离。测试集不用于训练和挑选最佳 checkpoint。[导出包的格式和 795/654 来源](https://docs.ultralytics.com/datasets/depth/nyu-depth-v2/)

令有效像素上的 `d = log(pred) - log(target)`，代码实际使用：

```text
SILog = 10 * sqrt(max(mean(d²) - 0.85 * mean(d)², 1e-6))
Full  = SILog + 0.1 * masked_L1 + 0.05 * edge_aware_smoothness
```

平滑项对 `pred / 10` 的水平和垂直深度差分计算绝对值，并使用 RGB 差分的 `exp(-mean_channel(abs(diff)))` 加权。归一化常数固定为 10，改变 max-depth 不会自动改变该常数。正式默认训练用 AdamW，lr=0.0002，weight_decay=0.0001；验证 RMSE 驱动学习率衰减并选择 best.pt。

### 评估与点云

评估在缩小后的输入分辨率计算，按所有有效像素汇总，并使用缩放后的 Eigen crop；不做尺度对齐或测试时增强。这与某些论文的原分辨率、逐图平均、其他裁剪或 scale alignment 协议不同，不能直接横向等同。不同实验必须保持协议一致，并报告配置。

点云是单张预测深度的反投影，使用固定 NYU Kinect 内参，输出坐标 x 向右、y 向上、z 向前；不是多视角融合或完整场景网格。用其他相机拍摄的图片需要对应标定，现有默认内参只适合示意。

## 四 文档补齐内容

1. [CLOUD_GUIDE.md](CLOUD_GUIDE.md)：云服务器准备、SSH、公有/私有仓库拉取、隔离环境、GPU 核验、自动/手动下载、数据检查、真实数据试跑、tmux 正式训练、续训、测试、预测、消融、结果下载及排错。
2. [GITHUB_GUIDE.md](GITHUB_GUIDE.md)：本地初始提交；GitHub CLI 创建并推送；网页创建空仓库后 push；登录认证；远程冲突和常见错误；云端改动和实验摘要的提交。
3. README 和 RUN_COMMANDS：增加详细文档入口，并修正数据划分、输出、评估边界和常用指令。

教程采用 GitHub 作为仓库平台，Windows PowerShell 和 Ubuntu Bash 分开编写。账号、私有/公开选择、服务器 IP 和 SSH 端口由用户在实际执行时填写。本次未创建、登录或推送远程仓库。

## 五 验证记录

初次验证发现本机全局 Anaconda 的 NumPy 不完整，导入 torch 时出现 `module 'numpy' has no attribute 'array'`。在工作目录建立 venv，复用已有依赖并在 venv 内单独安装 NumPy 和 PyTorch，没有改动全局 Python。最终使用 Python 3.11.7、PyTorch 2.5.1+cpu、NumPy 1.26.4、Pillow 10.2.0、matplotlib 3.7.3、pytest 7.4.0 验证。

| 交付验证 | 结果 |
| --- | --- |
| `python -m pytest -q` | 10 passed，7.65 秒 |
| `python scripts/smoke_test.py` | 双模型均完成准备、数据检查、训练、续训、评估、单图推理，退出码 0 |
| Python 语法 | 13 个源码文件通过 |
| 两个 .sh 脚本 | 分别通过 bash -n |
| 教程命令语法 | 45 段 Bash 和 20 段 PowerShell 通过解析；Python 命令参数与脚本定义核对 |
| 文档链接 | 本地相对文件链接均存在 |

PyTorch 2.5.1 会对兼容旧版本的 `torch.cuda.amp` API 发出 FutureWarning，不影响本次运行。GPU AMP 路径未实际训练验证；CPU 半精度损失梯度有回归测试。测试 venv 复用了系统其他包，不作为完全隔离的 lockfile 环境；云端应按教程创建新环境，并记录自己的 `pip freeze`。

检查范围包括：Python 语法、Shell 语法、模型输出范围、损失梯度、半精度损失、空指标拒绝、非有限预测拒绝、毫米转换和 8-bit 深度拒绝、点云输出，以及两个模型 prepare → check → train → resume → evaluate → predict 的完整调用链。

临时夹具和测试环境没有复制到交付项目。真实 NYU 数据未下载，未在云服务器执行 50 epoch 正式实验；因此没有生成真实性能表，也没有把测试夹具成绩当作真实结果。

## 六 正式报告仍需补充

| 待补项 | 完成方式 |
| --- | --- |
| 真实实验结果表 | 从三组实际 metrics.json 填 RMSE、MAE、AbsRel、δ1，注明输入尺寸、crop 和 aggregation |
| 训练与验证曲线 | 使用真实 history.csv / history.png，不采用自检夹具 |
| 效果图和失败案例 | 保存 RGB/真值/预测/误差图，分析边缘、远距离和遮挡区域 |
| 点云展示 | 展示 PLY 并注明固定内参和单图重建的局限 |
| 可复现记录 | 保存提交哈希、依赖、GPU、训练配置、数据划分和随机种子 |
| 方法有效性 | 同条件对比，必要时多个种子；若改进无收益，如实解释 |
| 授权和许可证 | 由所有者决定代码许可证；数据引用原作者，不把数据使用权视为代码许可证 |

满足运行验收并补齐上述真实证据后，才形成有可核验结果的课程项目；目前代码和教程不预先声称达到某个精度。
