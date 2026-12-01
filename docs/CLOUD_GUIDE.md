# 云服务器部署与完整运行教程

按“本机提交代码 → 创建并推送 GitHub 仓库 → SSH 登录服务器 → 拉取代码 → 配环境 → 下载并检查数据 → 自检 → 正式训练 → 评估 → 单图预测 → 保存结果”执行。尚未建仓时先阅读 [GitHub 两种建仓教程](GITHUB_GUIDE.md)。本教程以 Ubuntu 22.04/24.04、NVIDIA GPU、Bash 为例，Windows 命令会单独标明。

以下路径假设服务器项目放在 `~/projects/nyu_depth_project`，数据放在项目的 `data/raw_nyu`。如果云平台要求使用持久数据盘，请将项目整体放到该盘，再同步修改后续路径。`YOUR_GITHUB_USER`、服务器 IP、端口、用户名和密钥路径都要换成自己的值。

## 一 服务器准备与 SSH 登录

容量规划可先按 4 vCPU、16 GB RAM、8 GB 或更多 GPU 显存、20 GB 以上可用磁盘准备；这是本项目实验的起步预算，不是实测最低要求或吞吐保证。实际可根据分辨率、batch size 和保存的实验数调整。优先使用云平台已安装 NVIDIA 驱动的 PyTorch / CUDA 镜像。

在 **Windows PowerShell** 登录：

```powershell
$ServerAddress = '替换成服务器IP或域名'
$ServerUser = 'ubuntu'
$SshPort = 22
ssh -p $SshPort "$ServerUser@$ServerAddress"
```

若服务商提供私钥文件：

```powershell
ssh -i 'C:\Users\你的用户名\.ssh\云服务器私钥' -p $SshPort "$ServerUser@$ServerAddress"
```

云平台若使用 root 用户或自定义端口，按控制台给出的登录命令替换。登录成功后以下均为 **Ubuntu Bash**：

```bash
uname -a
python3 --version
nvidia-smi
df -h
free -h
sudo apt-get update
sudo apt-get install -y git curl unzip tmux python3-venv python3-pip
```

root 环境可以去掉 `sudo`。如果 `nvidia-smi` 失败，先检查云平台是否挂载 GPU、镜像是否包含驱动；安装 Python 包本身不能修好缺失的 GPU 驱动。

## 二 从 GitHub 拉取项目

### 公开仓库

```bash
mkdir -p ~/projects
cd ~/projects
REPO_OWNER=YOUR_GITHUB_USER
git clone "https://github.com/$REPO_OWNER/nyu_depth_project.git"
cd nyu_depth_project
git log -1 --oneline
```

### 私有仓库使用 SSH

云服务器登录密钥和 GitHub 仓库访问密钥是两个用途。这里为服务器生成专用 GitHub 密钥，文件名使用 `id_ed25519_nyu`；如果已经存在，复用已确认配置的密钥，不覆盖：

```bash
mkdir -p ~/.ssh
chmod 700 ~/.ssh
test -f ~/.ssh/id_ed25519_nyu || ssh-keygen -t ed25519 -C "nyu-cloud" -f ~/.ssh/id_ed25519_nyu
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519_nyu
cat ~/.ssh/id_ed25519_nyu.pub
```

复制 `.pub` 公钥，在 GitHub 仓库 **Settings → Deploy keys → Add deploy key** 中添加。仅训练和拉取不需要勾选 Allow write access；如果之后要从服务器推送代码，则该 key 需要写权限，或者使用有该仓库写入权的账号 SSH key。GitHub 文档：[生成 SSH key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent)。

```bash
ssh -i ~/.ssh/id_ed25519_nyu -o IdentitiesOnly=yes -T git@github.com
```

首次连接根据 [GitHub 连接测试说明和公开 SSH 指纹](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/testing-your-ssh-connection)确认主机身份；成功提示包含 `successfully authenticated`，并说明不提供 shell，退出码为 1。这不是认证失败。

```bash
mkdir -p ~/projects
cd ~/projects
REPO_OWNER=YOUR_GITHUB_USER
GIT_SSH_COMMAND='ssh -i ~/.ssh/id_ed25519_nyu -o IdentitiesOnly=yes' \
  git clone "git@github.com:$REPO_OWNER/nyu_depth_project.git"
cd nyu_depth_project
git config core.sshCommand 'ssh -i ~/.ssh/id_ed25519_nyu -o IdentitiesOnly=yes'
```

以后更新代码：

```bash
cd ~/projects/nyu_depth_project
git status
git pull --ff-only
```

不要在训练过程中更新正在使用的代码。先完成或停止训练，再更新并记录提交哈希。

## 三 创建 Python 环境

下面使用独立 venv。若已经使用云平台可用的 Conda/PyTorch 环境，也可以在那个环境内运行，但要逐项检查版本和 GPU，避免混用不同环境的 `pip`。

```bash
cd ~/projects/nyu_depth_project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
which python
python --version
```

### 安装 PyTorch

以下是官方历史版本中已提供的 **PyTorch 2.5.1 + CUDA 12.1** wheel 示例，适用于其支持的 NVIDIA GPU、Python 3.10–3.12 和兼容驱动。项目不依赖 torchvision / torchaudio，不必额外安装。新一代显卡可能需要更新的 PyTorch/CUDA wheel；此时按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 选择支持你的显卡和 Python 的命令，不机械使用旧版本。[2.5.1 官方 wheel 命令](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

如果只有 CPU，改用下面一条，二者选一：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

`nvidia-smi` 中的 CUDA Version 是驱动报告的 CUDA 支持版本，不等于当前 Python wheel 的 CUDA runtime，也不要求和 `torch.version.cuda` 完全同号。预编译 wheel 通常不需要另装完整 CUDA Toolkit；GPU 运行仍需要兼容的系统驱动，具体兼容限制见 [NVIDIA 兼容说明](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)。

### 安装其余依赖并验证

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -c "import torch; print('torch:', torch.__version__); print('wheel CUDA:', torch.version.cuda); print('GPU available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

租的是 GPU 服务器时，再执行真正的 CUDA 运算检查；失败就先排查，不直接开始长训练：

```bash
python -c "import torch; assert torch.cuda.is_available(), 'GPU不可用'; x=torch.rand(256,256,device='cuda'); print((x@x).mean().item())"
```

记录实际环境，用于复现实验：

```bash
mkdir -p logs
python -m pip freeze > logs/environment.txt
git rev-parse HEAD > logs/code_commit.txt
nvidia-smi > logs/nvidia-smi.txt
```

## 四 先做无需下载数据的程序自检

```bash
python -m pytest -q
python scripts/smoke_test.py
```

自检使用临时目录中的微型 RGB/毫米深度夹具，以 CPU 跑通 U-Net 和 ResUNet 的数据准备、检查、训练 1 epoch、续训至第 2 epoch、评估和单图推理。看到 `SMOKE TEST PASSED` 才表示这些程序接口贯通。夹具不是 NYU 数据，运行结束清理，其指标不能写入实验报告。

## 五 下载和准备 NYU Depth V2

### 自动方式

```bash
bash scripts/download_nyu.sh
```

脚本下载 [发布方 PNG 导出包](https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip)，保存在 `data/nyu-depth-png.zip`，检查 ZIP 完整性后解压到 `data/raw_nyu`，再生成 `splits.json`。脚本支持重试和已有下载续传；ZIP 验证不是发布者提供的密码学校验和。

这个项目读取的是 PNG 导出包，不直接读取 NYU 原始 `.mat` / raw 视频格式。[格式来源](https://docs.ultralytics.com/datasets/depth/nyu-depth-v2/) 标明同名 RGB/uint16 毫米深度配对。

### 手工下载备用方式

自动脚本网络中断后可以重新运行；也可分步执行：

```bash
mkdir -p data/raw_nyu
curl -L --fail --retry 5 --continue-at - \
  https://github.com/ultralytics/assets/releases/download/v0.0.0/nyu-depth-png.zip \
  -o data/nyu-depth-png.zip
unzip -tq data/nyu-depth-png.zip
unzip -oq data/nyu-depth-png.zip -d data/raw_nyu
python scripts/prepare_nyu.py --source data/raw_nyu --seed 42 --val-ratio 0.1
```

如果服务器无法访问 GitHub Releases，可以在本机下载相同 ZIP，再从 **Windows PowerShell** 上传：

```powershell
$ServerAddress = '替换成服务器IP或域名'
$ServerUser = 'ubuntu'
$SshPort = 22
scp -P $SshPort 'D:\下载目录\nyu-depth-png.zip' "${ServerUser}@${ServerAddress}:~/projects/nyu_depth_project/data/nyu-depth-png.zip"
```

上传前在服务器创建 `data/`，随后执行上述 `unzip` 和 `prepare_nyu.py`；服务器认证需要私钥时给 scp 加 `-i '私钥路径'`。`scp -P` 是大写 P，`ssh -p` 是小写 p。

### 确定数据根目录并检查

必须指向 **包含 splits.json 的目录**，不要根据 ZIP 是否带顶层目录猜路径：

```bash
find "$PWD/data/raw_nyu" -name splits.json -print
SPLIT_FILE=$(find "$PWD/data/raw_nyu" -name splits.json -print -quit)
test -n "$SPLIT_FILE" || { echo '没有找到 splits.json，请先准备数据'; exit 1; }
export DATA_ROOT=$(dirname "$SPLIT_FILE")
printf 'DATA_ROOT=%s\n' "$DATA_ROOT"
python scripts/check_data.py --data "$DATA_ROOT" --expect-official-counts
```

预期为 train=715、val=80、test=654；RGB 与深度文件应都能打开，数据检查最终输出通过。检查使用 240×320 分辨率统计有效像素，正式训练仍应使用自己的分辨率。它检查路径重叠，不证明内容级或场景级去重。

如果 find 找出多个 splits.json，手工选定正确版本并设置 `export DATA_ROOT=/实际绝对目录`。数据训练开始后不要重新改 seed 或重分割。新 SSH 会话的变量不会自动保留，后续重新设置 DATA_ROOT。

## 六 先验证真实数据上的一次训练

以下 smoke_real 使用真实训练/验证集跑 1 epoch，能检查真实数据读取和 GPU 训练；这是试运行，不是最终实验。输入尺寸较小，降低首次排错成本。

```bash
python -u scripts/train.py --data "$DATA_ROOT" --out runs/smoke_real \
  --model resunet --loss full --epochs 1 --batch-size 2 \
  --height 160 --width 224 --workers 2
```

检查是否生成 `best.pt`、`last.pt`、`history.csv`、`history.png`、`summary.json`。不要通过反复查看 test 指标调整训练超参数，先以 val 结果排查。再次试跑需换一个新的 `--out`；同目录续训用下一节的 `--resume`。

## 七 正式训练与断线保持

使用 tmux 保持远程会话。进入 tmux 后重新激活环境并设置数据路径，避免依赖旧会话状态：

```bash
tmux new -s nyu
cd ~/projects/nyu_depth_project
source .venv/bin/activate
SPLIT_FILE=$(find "$PWD/data/raw_nyu" -name splits.json -print -quit)
test -n "$SPLIT_FILE" || { echo '未找到数据'; exit 1; }
export DATA_ROOT=$(dirname "$SPLIT_FILE")
mkdir -p logs
set -o pipefail
python -u scripts/train.py \
  --data "$DATA_ROOT" --out runs/nyu_resunet_full \
  --model resunet --loss full --epochs 50 --batch-size 4 \
  --height 240 --width 320 --max-depth 10 --lr 0.0002 --workers 4 \
  2>&1 | tee logs/nyu_resunet_full.log
```

出现 `Device: cuda` 表示使用 GPU；每轮会输出 train_loss、val_loss、val_rmse 等。按 **Ctrl+B，松开，再按 D** 离开 tmux，任务继续。关闭 SSH 前先 detach；Ctrl+C 会中止当前训练。

重连后：

```bash
tmux ls
tmux attach -t nyu
```

另开 SSH 窗口监控：

```bash
nvidia-smi
tail -f ~/projects/nyu_depth_project/logs/nyu_resunet_full.log
```

tmux 能保持会话，不会在服务器关机或进程崩溃后自动重新训练。遇到中断，恢复到最后完成的 epoch：

```bash
cd ~/projects/nyu_depth_project
source .venv/bin/activate
SPLIT_FILE=$(find "$PWD/data/raw_nyu" -name splits.json -print -quit)
test -n "$SPLIT_FILE" || { echo '未找到数据'; exit 1; }
export DATA_ROOT=$(dirname "$SPLIT_FILE")
set -o pipefail
python -u scripts/train.py \
  --data "$DATA_ROOT" --out runs/nyu_resunet_full \
  --model resunet --loss full --epochs 50 --batch-size 4 \
  --height 240 --width 320 --max-depth 10 --lr 0.0002 --workers 4 \
  --resume runs/nyu_resunet_full/last.pt \
  2>&1 | tee -a logs/nyu_resunet_full.log
```

`--epochs 50` 表示总目标为 50，不是再训 50 轮；已完成 50 轮时需提高总目标。保留同目录 `last.pt` 和 `best.pt`，保持模型、损失、尺寸、batch size、学习率、随机种子和 splits.json 一致。恢复优化器、学习率调度器、AMP 和历史，但不保证增强/采样的随机状态逐位重现；中断的半轮会重跑。

## 八 测试集评估与单图预测

确定配置、训练结束后，在 654 张 held-out test 图像上做最终评估：

```bash
python scripts/evaluate.py --data "$DATA_ROOT" \
  --checkpoint runs/nyu_resunet_full/best.pt \
  --out outputs/nyu_resunet_full_test --batch-size 4 --workers 4
cat outputs/nyu_resunet_full_test/metrics.json
```

metrics.json 中应有 `samples: 654`、正的 valid_pixels、RMSE/MAE/AbsRel/δ1、输入尺寸和评估口径。默认缩放后的 Eigen crop、无尺度对齐，在低分辨率真值上按所有有效像素汇总。具体定义和可比性见 [README](../README.md)。`--max-samples 8` 仅控制保存示例数，测试指标仍用完整数据。

如需全图评估，另存目录：

```bash
python scripts/evaluate.py --data "$DATA_ROOT" \
  --checkpoint runs/nyu_resunet_full/best.pt \
  --out outputs/nyu_resunet_full_test_fullframe --no-eigen-crop
```

用测试集第一张 RGB 演示推理，路径从 splits.json 获取，避免猜文件名：

```bash
IMAGE_PATH=$(python -c 'import json,os; from pathlib import Path; r=Path(os.environ["DATA_ROOT"]); d=json.loads((r/"splits.json").read_text()); print(r/d["test"][0]["image"])')
python scripts/predict.py --image "$IMAGE_PATH" \
  --checkpoint runs/nyu_resunet_full/best.pt --out outputs/single_image
```

也可把 `--image` 换成自己的 RGB 图片绝对路径。输出 `depth_m.npy`（米）、`depth.png`（彩色图）、`pointcloud.ply`（彩色点云）；非 NYU 相机图像使用固定 NYU 内参只适合几何示意。

## 九 三组消融实验

正式写课程报告时，可在预先确定配置后运行：

```bash
EPOCHS=50 BATCH_SIZE=4 HEIGHT=240 WIDTH=320 WORKERS=4 \
  bash scripts/run_experiments.sh "$DATA_ROOT"
```

脚本顺序执行 A_unet_silog、B_resunet_silog、C_resunet_full，每组训练结束后测试，分别写入 `runs/` 和 `outputs/` 同名目录。三组保持相同数据划分、分辨率和 epoch，比较时还应报告参数量、耗时和种子；单次运行不提供统计显著性。

如果脚本中途终止，不要直接覆盖重跑已有目录。单独用 `train.py --resume` 完成中断组并评估，再按脚本中的命令运行未开始组。组间不能直接拿对方权重续训。

## 十 取回结果与保存实验记录

在服务器项目目录打包结果：

```bash
mkdir -p outputs
tar -czf outputs/nyu_results.tar.gz runs/nyu_resunet_full outputs/nyu_resunet_full_test outputs/single_image logs
```

在 **Windows PowerShell** 下载：

```powershell
$ServerAddress = '替换成服务器IP或域名'
$ServerUser = 'ubuntu'
$SshPort = 22
scp -P $SshPort "${ServerUser}@${ServerAddress}:~/projects/nyu_depth_project/outputs/nyu_results.tar.gz" 'D:\zhuomian\读研期间\'
```

也可仅下载最佳权重和单张图：

```powershell
scp -P $SshPort "${ServerUser}@${ServerAddress}:~/projects/nyu_depth_project/runs/nyu_resunet_full/best.pt" 'D:\zhuomian\读研期间\'
scp -P $SshPort "${ServerUser}@${ServerAddress}:~/projects/nyu_depth_project/outputs/single_image/pointcloud.ply" 'D:\zhuomian\读研期间\'
```

云端改动代码及小体积实验摘要的提交命令见 [GitHub 教程第四节](GITHUB_GUIDE.md#四-日常更新与云端修改后的推送)。训练数据、模型大文件仍保存在持久存储，释放服务器前先确认备份可读取。

## 十一 常见故障

| 故障 | 排查和处理 |
| --- | --- |
| CUDA 不可用 | `nvidia-smi`、`which python`、`torch.version.cuda`，核对是不是 CPU wheel 或激活错环境 |
| `no kernel image` | GPU 架构与 wheel 不匹配，改用官方支持该显卡的新版本 |
| 显存不足 | 保留 AMP，将 batch size 降到 2/1，再用 160×224；变更实验参数后用新输出目录 |
| DataLoader worker / shared memory 错误 | 给 train/evaluate 加 `--workers 0`；核查容器共享内存 |
| 找不到 splits.json | 重跑 prepare，DATA_ROOT 必须是 splits.json 所在目录 |
| 数据是 8-bit 或没有有效深度 | 用正确 uint16 毫米 PNG 导出包，不把彩色深度展示图当作真值 |
| ZIP 损坏或下载中断 | 重跑下载脚本；手动 `unzip -tq`；无断点支持时去掉 curl 的 `--continue-at -` 完整重下 |
| `$'\r'` 或 `bash\r` | 在仓库按 .gitattributes 重新检出 LF 脚本；当前文件可 `sed -i 's/\r$//' scripts/*.sh` |
| `Output contains a previous run` | 换新 `--out`，或提供同目录 `last.pt` 续训 |
| Resume configuration mismatch | 使用原始配置和 splits.json；改变尺寸等应作为新实验 |
| 没有桌面但要保存图片 | 脚本已使用 matplotlib Agg，直接保存 PNG，无需图形桌面 |
| Windows NumPy 导入异常 | 用独立环境重装依赖，不继续复用损坏的全局环境 |

## 十二 跑通后的验收清单

1. 单元测试和临时夹具 smoke test 成功。
2. 真实数据检查为 715 / 80 / 654（默认参数），所有样本格式和有效深度检查通过。
3. 正式训练生成 best.pt、last.pt、config.json、history.csv、history.png、summary.json。
4. 测试输出 metrics.json，samples=654，指标有限且有效像素数大于 0。
5. 单图输出深度数组、彩色深度图和可打开的 PLY。
6. 保存代码提交、依赖版本、GPU 信息、划分参数和训练配置；结果已取回或放入持久存储。

完成这些可以说明项目已在你的云端环境跑通。模型是否优于基线仍要根据真实对比结果判断，不能由“程序成功运行”推出。
