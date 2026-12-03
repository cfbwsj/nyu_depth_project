# Ubuntu / 单卡部署

本项目使用官方预训练米制深度模型，训练是可选的小样本适配。
完整且唯一的参数说明见 [README](../README.md)，复制命令见 [RUN_COMMANDS.txt](../RUN_COMMANDS.txt)。

1. `nvidia-smi` 确认驱动可用，预留约 10 GB 可用磁盘（模型、依赖和检查点）及 16 GB+ 内存。
2. Python 3.10–3.12 建立独立虚拟环境；当前本机已使用 Python 3.12。
3. 先安装 `torch==2.9.1+cu126`（官方 cu126 源），再安装 `requirements-dev.txt`。
4. 已有数据无需重新下载；新机器运行 `bash scripts/download_nyu.sh`。
5. 运行 `python scripts/download_model.py --size large`，固定 revision 后所有运行离线加载。
6. 执行离线测试、数据校验、GPU benchmark，确认真实参数更新和本机显存，再启动正式微调。
7. 先在 val 评估原始预训练模型。使用新 `artifacts/` 子目录保存实验，避免覆盖已有结果。
8. 保留 `best.pt` 与 `last.pt`，续训使用相同配置、同一输出目录。
9. 仅在配置选定后执行 test。将 `metrics.json`、模型来源与协议一并取回。

下载器验证 TLS 和文件格式；如果 HTTPS 证书校验失败，应修复网络/DNS/CA 或使用可信网络下载后整体复制 `checkpoints/dav2-indoor-large`，不要全局关闭证书验证。目录须包含 `config.json`、`preprocessor_config.json`、`model.safetensors` 和下载器生成的 `provenance.json`。

不需要 Docker，也不需要编译自定义 CUDA 扩展。本项目不是 ROS catkin 工程。
