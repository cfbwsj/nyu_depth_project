# NYU Depth V2：单目深度估计与三维点云重建

本项目使用 **NYU Depth V2 labeled PNG** 数据进行正式实验，不附带已训练权重或真实实验成绩。测试脚本只在临时目录生成微型夹具验证程序流程，不用于报告模型性能。

## 完整教程与检查结果

- [云服务器完整部署教程](docs/CLOUD_GUIDE.md)：SSH、拉取、环境、数据下载、训练、续训、评估、推理和取回结果。
- [GitHub 建仓与推送教程](docs/GITHUB_GUIDE.md)：CLI 和网页建仓两种方式、Windows PowerShell 命令及云端推送。
- [代码与项目描述检查报告](docs/PROJECT_REVIEW.md)：修复项、验证证据、模型与损失细节、评估限制和待补实验。
- [终端命令速查](RUN_COMMANDS.txt)。

## 1. 项目内容

- 输入：单张 RGB 室内图像。
- 输出：逐像素米制深度图（单位：m）。
- 基线模型：U-Net。
- 改进模型：轻量 ResNet-18-style Encoder + U-Net Decoder（残差编码器从头训练，不依赖预训练权重）。
- 损失：SILog 深度回归损失；改进配置额外加入 RGB 边缘感知平滑项和有效像素 L1 项。
- 指标：RMSE、MAE、AbsRel、δ1。
- 三维重建：使用 NYU Kinect 相机内参，将预测深度反投影为彩色 PLY 点云。

## 2. 数据集与划分

使用 Ultralytics 发布的 NYU Depth V2 labeled PNG 导出包。其目录结构为：

```text
nyu-depth-png/
├── images/
│   ├── train/       # 795 张训练图像
│   └── val/         # 654 张 Eigen held-out test 图像
└── depth/
    ├── train/       # 与 images/train 同名的 16-bit 深度 PNG
    └── val/         # 与 images/val 同名的 16-bit 深度 PNG
```

深度 PNG 以毫米保存，读取时除以 1000 转换为米。`prepare_nyu.py` 会将 795 张 source-train 按固定随机种子拆分为训练集和验证集（默认 90% / 10%），并完整保留 654 张 source-val 作为最终测试集。训练期间不会读取 test split。

默认 seed=42，实际划分为 **715 张 train、80 张 val、654 张 test**。内部验证按图像随机划分，并非按场景隔离。数据根目录确定后执行 `python scripts/check_data.py --data "$DATA_ROOT" --expect-official-counts` 检查数量、文件格式、重复路径和有效像素。

> 不要将 654 张测试图像用于训练或调参。报告中应注明训练集内部验证划分、Eigen test split、输入分辨率、深度范围及是否采用 Eigen crop。

## 3. 环境配置（Ubuntu）

建议 Python 3.10 或以上，并选择支持该 Python 版本的 PyTorch wheel。云端教程以 Ubuntu 22.04/24.04 为例，提供固定 PyTorch 版本的安装命令。项目不使用 Docker。

```bash
cd nyu_depth_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

安装 PyTorch：

- NVIDIA GPU：根据本机 CUDA 驱动，从 PyTorch 官网选择匹配的安装命令。
- CPU：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

安装其余依赖：

```bash
pip install -r requirements.txt
```

安装测试依赖并验证两个模型的完整程序流程：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python scripts/smoke_test.py
```

自检用 CPU 临时夹具完成数据准备、训练、续训、评估和单图推理；通过仅表示代码链路可运行，不代表真实数据上的模型质量。

检查 GPU：

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 4. 下载并准备 NYU 数据

项目提供的下载脚本会下载公开的 labeled PNG 导出包（约 1.5 GB），解压并生成 `splits.json`：

```bash
bash scripts/download_nyu.sh
```

默认数据放在 `data/raw_nyu/`。下载脚本最后会打印实际数据根目录。若需要手动准备已下载的数据：

```bash
python scripts/prepare_nyu.py --source /你的/NYU解压目录
```

`prepare_nyu.py` 会自动查找包含 `images/train`、`images/val`、`depth/train`、`depth/val` 的目录，并在该目录生成 `splits.json`。

查看数据划分：

```bash
find data/raw_nyu -name splits.json -print
```

后续命令中的 `DATA_ROOT` 必须指向 **splits.json 所在目录**。如果下载后数据直接位于 `data/raw_nyu`：

```bash
DATA_ROOT=data/raw_nyu
```

如果数据多套了一层目录，按 `find` 输出修改 `DATA_ROOT`，例如：

```bash
DATA_ROOT=data/raw_nyu/nyu-depth-png
```

## 5. 训练改进模型

推荐先训练 ResUNet + 完整损失：

```bash
python scripts/train.py \
  --data "$DATA_ROOT" \
  --out runs/nyu_resunet_full \
  --model resunet \
  --loss full \
  --epochs 50 \
  --batch-size 4 \
  --height 240 \
  --width 320 \
  --max-depth 10 \
  --lr 0.0002
```

训练结束后：

- 最优权重：`runs/nyu_resunet_full/best.pt`
- 每轮续训检查点：`runs/nyu_resunet_full/last.pt`
- 每轮训练记录：`runs/nyu_resunet_full/history.csv`
- 训练配置：`runs/nyu_resunet_full/config.json`
- 最佳验证结果摘要：`runs/nyu_resunet_full/summary.json`

训练自动使用 CUDA；CUDA 可用时默认启用 AMP 混合精度。

每个 epoch 保存日志及续训状态，结束生成 `history.png`。已有训练目录不会被新任务静默覆盖；续训用 `--resume runs/nyu_resunet_full/last.pt`，其他配置与原任务一致，`--epochs` 是目标总轮数。必须保留同目录的 `best.pt`。支持按 epoch 恢复，不保证随机增强和批次顺序逐位重现。

### RTX 3050 Ti 显存不足时

降低输入分辨率和 batch size：

```bash
python scripts/train.py \
  --data "$DATA_ROOT" \
  --out runs/nyu_resunet_full_160 \
  --model resunet --loss full \
  --epochs 50 --batch-size 2 \
  --height 160 --width 224 --max-depth 10
```

如果仍然显存不足，继续将 batch size 降至 1，并保留 AMP。`--no-amp` 用于排查数值问题，通常会增加显存占用。不同分辨率的结果需注明条件；高宽须至少为 32，且能被 16 整除。

## 6. 测试集评估

训练完成后，在 654 张独立测试图像上评估：

```bash
python scripts/evaluate.py \
  --data "$DATA_ROOT" \
  --checkpoint runs/nyu_resunet_full/best.pt \
  --out outputs/nyu_resunet_full_test \
  --batch-size 4
```

默认使用缩放到当前分辨率的 Eigen crop 计算指标，不进行 scale alignment。若需要全图指标：

```bash
python scripts/evaluate.py --data "$DATA_ROOT" \
  --checkpoint runs/nyu_resunet_full/best.pt \
  --out outputs/nyu_resunet_full_test_fullframe \
  --no-eigen-crop
```

输出：

```text
outputs/nyu_resunet_full_test/
├── metrics.json
├── sample_00/
│   ├── depth_comparison.png
│   ├── pred_depth_m.npy
│   └── pred_pointcloud.ply
├── sample_01/
└── ...
```

指标定义：

- RMSE（m）：越低越好。
- MAE（m）：越低越好。
- AbsRel：平均绝对相对误差，越低越好。
- δ1：`max(pred / gt, gt / pred) < 1.25` 的有效像素比例，越高越好。

指标在模型输入分辨率上计算：真值最近邻缩小，而非将预测放大到原始 480×640；裁剪坐标为原图 `y=[45,471)、x=[41,601)` 的等比缩放。所有图像的有效像素合并统计，不是逐图求指标后平均；有效范围为 `0.1 < depth <= max_depth`。因此不能直接和不同裁剪、分辨率、聚合方式或尺度对齐的论文指标比较。

`--max-samples` 只限制保存的可视化数量，指标始终覆盖整个测试集。默认保存前 8 张示例，仅 `sample_00` 导出点云。

## 7. 运行对比实验（建议用于课程报告）

脚本依次训练并测试三组模型：

1. U-Net + SILog：基础模型。
2. ResUNet + SILog：比较残差编码器的影响。
3. ResUNet + Full：比较边缘感知平滑和 L1 辅助项的影响。

```bash
bash scripts/run_experiments.sh "$DATA_ROOT"
```

默认 50 epochs、batch size 4、240×320。可在运行前覆盖参数：

```bash
EPOCHS=30 BATCH_SIZE=2 HEIGHT=160 WIDTH=224 \
  bash scripts/run_experiments.sh "$DATA_ROOT"
```

每组测试指标保存在 `outputs/<实验名>/metrics.json`。所有模型都在相同的训练/验证/测试划分上运行。

## 8. 单张图像推理与点云导出

```bash
python scripts/predict.py \
  --image /path/to/your_image.jpg \
  --checkpoint runs/nyu_resunet_full/best.pt \
  --out outputs/single_image
```

输出深度 `.npy`、彩色深度图 `.png` 和三维点云 `.ply`。PLY 可用 CloudCompare、MeshLab 或 Open3D 查看。点云反投影使用 NYU Kinect v1 的相机内参，并按当前预测分辨率缩放。

单图文件名为 `depth_m.npy`、`depth.png`、`pointcloud.ply`。坐标 x 向右、y 向上、z 向前，单位米。非 NYU 相机图像使用默认内参只能作几何示意，真实尺寸需对应相机标定；当前不提供多视角配准或网格重建。

## 9. 目录结构

```text
nyu_depth_project/
├── README.md
├── requirements.txt
├── src/
│   ├── data.py
│   ├── models.py
│   ├── losses.py
│   ├── metrics.py
│   └── utils.py
├── scripts/
│   ├── download_nyu.sh
│   ├── prepare_nyu.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── run_experiments.sh
└── tests/
    └── test_core.py
```

`data/`、`runs/` 和 `outputs/` 均由用户运行时生成，不随代码压缩包提供。

另有 `docs/` 详细教程、`scripts/check_data.py` 数据检查、`scripts/smoke_test.py` 自检、`requirements-dev.txt` 测试依赖和 `.gitattributes` 换行约定。`logs/`、虚拟环境、权重和数据也不会提交到 Git。项目尚未指定开源许可证，由所有者在公开发布前决定。

## 10. 数据集引用

Silberman, N., Hoiem, D., Kohli, P., & Fergus, R. (2012). *Indoor Segmentation and Support Inference from RGBD Images*. European Conference on Computer Vision (ECCV).

NYU Depth V2 原始数据集页面：<https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html>

NYU Depth V2 labeled PNG 数据格式与下载说明：<https://docs.ultralytics.com/datasets/depth/nyu-depth-v2>
