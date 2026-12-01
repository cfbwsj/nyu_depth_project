# GitHub 创建仓库与推送完整教程

先在本机把项目推到 GitHub，再让云服务器拉取、下载数据和训练。以下两种建仓方式任选一种，最终都是同一个流程：本地代码 → Git 提交 → GitHub 仓库 → 云服务器。本文只提供操作步骤，本次未实际创建远程仓库。

本机命令使用 **Windows PowerShell**；云服务器命令使用 **Ubuntu Bash**。代码块中的 `YOUR_GITHUB_USER`、邮箱、服务器地址需要替换；不要照抄占位符。PowerShell 不使用 Bash 的反斜杠续行，以下 Windows 命令均逐行执行。

## 一 本机准备和第一次提交

### 1 安装 Git

打开 PowerShell：

```powershell
git --version
```

如果找不到 Git，通过 [Git for Windows](https://git-scm.com/download/win) 安装，或执行：

```powershell
winget install --id Git.Git -e --source winget
```

安装后关闭并重新打开终端。进入你实际的项目目录：

```powershell
Set-Location -LiteralPath 'D:\zhuomian\读研期间\nyu_depth_project'
Get-ChildItem -Force
```

本次检查时此目录尚无 `.git`。第一次初始化执行一次：

```powershell
git init -b main
git config user.name "你的提交显示名"
git config user.email "你的GitHub已验证邮箱或noreply邮箱"
git config core.autocrlf false
git status
```

这里的 name 是提交作者显示名，email 是 GitHub 已验证邮箱或账号设置页提供的 noreply 邮箱；它们不是登录密码。这些设置仅作用于本仓库。已有仓库不要重复初始化或随意改分支名。

### 2 检查提交范围

项目 `.gitignore` 已排除 `data/`、`runs/`、`outputs/`、`logs/`、虚拟环境、模型权重和 `.env`。`.gitattributes` 强制 `.sh` 使用 LF，避免 Linux 的 `bash\r` / `$'\r'` 错误。

```powershell
git status --short --ignored
git add .
git diff --cached --stat
git diff --cached --name-only
git commit -m "Initial NYU depth estimation project"
git log -1 --oneline
```

暂存清单应以代码、测试和文档为主。数据与训练产物在服务器生成，不需要随项目上传。

## 二 方式 A 使用 CLI 创建仓库并推送

此方式用 GitHub CLI 的 `gh repo create` 创建远程仓库。`git init` 只创建本地仓库，不会在 GitHub 上建仓。

### 1 安装和登录 GitHub CLI

```powershell
winget install --id GitHub.cli -e --source winget
```

重新打开 PowerShell 后：

```powershell
gh --version
gh auth login --hostname github.com --git-protocol https --web
gh auth status
gh auth setup-git
```

`gh auth login` 会提示浏览器登录或显示一次性设备码，按提示在浏览器完成授权。`setup-git` 让 Git 使用 CLI 的身份凭据。安装方法见 [GitHub CLI 官方项目](https://github.com/cli/cli#installation)。

### 2 创建并推送

先完成“一”的初始提交，在项目目录设置账号和仓库名：

```powershell
Set-Location -LiteralPath 'D:\zhuomian\读研期间\nyu_depth_project'
$RepoOwner = 'YOUR_GITHUB_USER'
$RepoName = 'nyu_depth_project'
gh repo create "$RepoOwner/$RepoName" --private --source=. --remote=origin --push --description "NYU Depth V2 monocular depth estimation and point cloud reconstruction"
```

默认示例创建私有仓库；如果决定公开，把 `--private` 改为 `--public`，两者只选一个。推送到组织时把 `$RepoOwner` 换成组织名，并确保账号有建仓权限。远程同名仓库已经存在时，不再执行 create，按方式 B 的远程绑定步骤推送即可。[参数说明](https://cli.github.com/manual/gh_repo_create)

### 3 确认成功

```powershell
git remote -v
git status
git ls-remote --heads origin main
gh repo view "$RepoOwner/$RepoName" --web
```

网页应能看到 README、scripts、src、tests、docs；本地 `git status` 应显示工作区干净且分支同步。此时可进入 [云端部署教程](CLOUD_GUIDE.md)。

## 三 方式 B 网页创建仓库再用终端推送

此方式无需安装 `gh`，只需要 Git 和浏览器。网页负责创建远程仓库，本地终端负责提交、绑定和推送；网页的文件上传不是 `git push`。

### 1 网页创建空仓库

1. 登录 [GitHub](https://github.com)，打开 [New repository](https://github.com/new)。
2. Owner 选自己的账号，Repository name 填 `nyu_depth_project`。
3. Description 可填 `NYU Depth V2 monocular depth estimation and point cloud reconstruction`。
4. 按需要选 Private 或 Public。
5. **不要勾选 Add a README，不要选择 .gitignore 和 license 模板**。本地已有这些说明文件，保持远程为空可避免两边各自出现初始提交。
6. 点击 Create repository。在 Quick setup 中复制 HTTPS URL，例如 `https://github.com/YOUR_GITHUB_USER/nyu_depth_project.git`。

以上操作对应 [GitHub 导入本地代码官方步骤](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)。

### 2 本地绑定并推送

完成“一”的初始提交后执行：

```powershell
Set-Location -LiteralPath 'D:\zhuomian\读研期间\nyu_depth_project'
$RepoOwner = 'YOUR_GITHUB_USER'
$RepoName = 'nyu_depth_project'
git remote add origin "https://github.com/$RepoOwner/$RepoName.git"
git remote -v
git push -u origin main
```

首次 HTTPS 推送，Git for Windows 的凭据管理器通常会打开浏览器登录。若终端询问 Username / Password，Username 为 GitHub 用户名，Password 使用具备此仓库写入权限的 Personal Access Token，不能用账号密码。优先使用浏览器凭据管理器，不把令牌拼进 URL 或项目文件。参见 [GitHub 身份验证说明](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-authentication-to-github)。

如果出现 `remote origin already exists`，先看 `git remote -v`，确认目标后再修改：

```powershell
git remote set-url origin "https://github.com/$RepoOwner/$RepoName.git"
git push -u origin main
```

刷新仓库网页，再执行 `git ls-remote --heads origin main`，应能看到 main 分支提交哈希。

### 3 如果网页误建了 README

不要直接强制推送覆盖远程。初次建仓、确认只有自己的 README 初始化提交时，先合并：

```powershell
git fetch origin
git merge origin/main --allow-unrelated-histories
```

若 README 冲突，打开文件，保留正确说明并删除 `<<<<<<<` / `=======` / `>>>>>>>` 标记，再执行：

```powershell
git add README.md
git commit -m "Merge remote initial README"
git push -u origin main
```

其他冲突文件也需处理后 `git add`。如果合并无冲突且 Git 已自动提交，则不需要再次 commit。

## 四 日常更新与云端修改后的推送

### 本机更新

```powershell
Set-Location -LiteralPath 'D:\zhuomian\读研期间\nyu_depth_project'
git status
git pull --ff-only
# 在这里编辑代码或文档
git add README.md docs scripts src tests requirements.txt requirements-dev.txt .gitignore .gitattributes RUN_COMMANDS.txt
git diff --cached --stat
git commit -m "Improve NYU training and deployment documentation"
git push
```

无更改时 commit 提示 `nothing to commit` 是正常的。`pull --ff-only` 失败表示分支有分叉，需要先查看 `git log --oneline --graph --all` 并解决分支关系；不要用强制推送代替处理。

### 云端改完代码后推送

以下在 **Ubuntu Bash** 执行；前提是服务器的 GitHub 凭据具备仓库写入权限。只有只读 deploy key 的服务器可拉取但不能推送。

```bash
cd ~/projects/nyu_depth_project
git config user.name "你的提交显示名"
git config user.email "你的GitHub邮箱"
git status
git add src scripts tests docs README.md RUN_COMMANDS.txt requirements.txt requirements-dev.txt .gitignore .gitattributes
git diff --cached --stat
git commit -m "Update NYU pipeline after cloud validation"
git push origin main
```

训练完成本身不会产生代码提交。要保存真实实验摘要，可把小体积指标和配置复制到单独的 `reports/` 目录，再提交这些文件：

```bash
mkdir -p reports/resunet_full
cp outputs/nyu_resunet_full_test/metrics.json reports/resunet_full/
cp runs/nyu_resunet_full/config.json reports/resunet_full/
cp runs/nyu_resunet_full/history.csv reports/resunet_full/
cp runs/nyu_resunet_full/summary.json reports/resunet_full/
python -m pip freeze > reports/resunet_full/environment.txt
git rev-parse HEAD > reports/resunet_full/code_commit.txt
git add reports/resunet_full
git diff --cached --stat
git commit -m "Add measured NYU experiment summary"
git push origin main
```

复制前确认这些文件确实属于本次完整真实实验，并检查配置中的本机绝对路径是否适合公开。大型 `.pt`、数据集和成批图片用服务器存储或对象存储保存，不通过普通代码仓库分发。

本机同步服务器提交：

```powershell
Set-Location -LiteralPath 'D:\zhuomian\读研期间\nyu_depth_project'
git pull --ff-only
```

## 五 常见问题

| 现象 | 处理 |
| --- | --- |
| `gh` 找不到 | 安装 CLI 并重新打开终端，或采用网页方式 |
| `src refspec main does not match any` | 执行 `git log -1` 确认有初始提交，再用 `git branch --show-current` 确认分支名 |
| `Repository not found` | 核对 URL、仓库所有者、仓库是否存在以及私有仓库访问权限 |
| `Authentication failed` | 重新浏览器登录；HTTPS 不接受账号密码作为 Git 密码 |
| `Permission denied (publickey)` | SSH 公钥没有配置或密钥未加载；按云端教程配置 SSH 或改用已认证的 HTTPS |
| `non-fast-forward` | `git fetch origin` 后检查并合并或变基，不直接 force push |
| 数据仍被 Git 跟踪 | `.gitignore` 不会取消已有跟踪；确认后用 `git rm -r --cached -- data runs outputs`（仅填写实际被跟踪目录），提交取消跟踪，不会删本地数据 |
| 大文件已进入历史导致推送失败 | 仅加入 ignore 不够，需要针对已有提交清理历史；先保留备份再处理，避免盲目重写共享历史 |

本教程中两种方式都是“创建仓库并推送本机项目”。后续在云服务器运行 Python 和下载数据，请继续阅读 [云服务器部署教程](CLOUD_GUIDE.md)。
