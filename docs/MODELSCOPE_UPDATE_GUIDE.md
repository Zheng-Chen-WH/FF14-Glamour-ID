# FF14 幻化装备识别器 — 单文件免解压版与魔搭社区自动更新指南

客户端为 **单文件免解压 `FF14幻化识别器.exe`（约 50 MB）**，发给任何人只需发这一个 `.exe`，双击即可运行，完全不用教对方解压；默认内置魔搭社区（ModelScope）公开数据集更新源，国内直连满速、0 费用、无需域名与绑卡。

- **默认数据集**：`Dendrobiumnobile/ff14-glamour-id-releases`（保持 **Public 公开**）
- **默认清单直链**：`https://www.modelscope.cn/datasets/Dendrobiumnobile/ff14-glamour-id-releases/resolve/master/version.json`
- **关闭方式**：默认检查是静默的；如需关闭，把 `%LOCALAPPDATA%\FF14GlamourID\config.json` 中的 `update_url` 改为 `off`。源码发行者可改 `desktop_app/version.py` 的 `DEFAULT_MODELSCOPE_REPO` 与 `DEFAULT_UPDATE_URL`。

---

## 一、一壳两用（同一份 EXE 自动判断）

| 分发方式 | 体积 | 用户体验 |
| --- | --- | --- |
| **单个 `FF14幻化识别器-v1.0.2.exe`** | ~50 MB | 直接发给朋友。双击 → 填 Key → 首次选择存放盘（默认 `%LOCALAPPDATA%\FF14GlamourID`，可点「更改目录...」切到其他盘）→ 自动从魔搭拉齐 4 个离线分包 → 本地模型与检索可离线使用（描述与精排仍调用用户自己的 VLM API）。 |
| **完整离线目录 `dist/FF14GlamourID/`** | ~2.7 GB | 自己拷到 U 盘或无网电脑。启动检测到同级目录已有 `runtime/` + `models/` + `data/`，直接跳过下载秒进主界面。 |

---

## 二、准备构建环境

`build_portable.py` 不属于日常识别运行链路。源码仓库不含离线运行时、模型和游戏渲染索引，需要先准备好下列素材：

| 环境变量 | 指向 |
| --- | --- |
| `FF14_GLAMOUR_RUNTIME_PYTHON_DIR` | 便携 CPU Python 运行时（默认 `vendor/runtime/python`） |
| `FF14_GLAMOUR_RUNTIME_SITE_PACKAGES_DIR` | 推理依赖的 `site-packages`（默认 `vendor/runtime/site-packages`） |
| `FF14_GLAMOUR_VISION_MODELS_DIR` | 本地的 DINOv3 与 ViTPose 模型目录（默认 `vendor/models`） |

BGE-M3 从 `%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots` 读取；装备索引从仓库的 `data/gear_index/` 读取。首次构建安装 `requirements-dev.txt` 中的 PyInstaller。

## 三、首次上传到魔搭网页端（手动拖拽）

生成全部发布产物（位于 `ms_release/`）：

```powershell
python desktop_app/publish_modelscope.py --skip-heavy
```

生成的 7 个文件：
1. `runtime-cpu-v1.zip`（CPU Python 3.12 推理运行时）
2. `model-bge-m3-fp16.zip`（BGE-M3 fp16 文本模型，`ZIP_STORED` 极速解压）
3. `model-vision-v1.zip`（DINOv3 + ViTPose 视觉模型，`ZIP_STORED` 极速解压）
4. `index-v7.4-v4.zip`（五部位装备特征索引）
5. `app-v1.0.2.zip`（单文件程序自更新包）
6. `FF14幻化识别器-v1.0.2.exe`（发给新用户的单文件免解压 EXE）
7. `version.json`（版本号、直链、SHA-256 与字节数清单）

**上传顺序铁律**：
1. 打开魔搭数据集页面 → 切换到 **「数据集文件」** → **先上传全部 `.zip` 文件**（以及可选的 `FF14幻化识别器-v1.0.2.exe`）。
2. 确认所有文件提交成功并在列表中可见后，**最后上传 `version.json`**（防止用户拉到新清单时分包尚未就绪）。

---

## 四、后续日常发版命令

### 1. 只更新装备索引库（FF14 新版本 / 优化描述库）
```powershell
python desktop_app/publish_modelscope.py `
  --app-version 1.0.2 `
  --index-version 7.5-v1 `
  --skip-heavy `
  --notes "新增 7.5 版本装备特征索引"
```
只需上传新 `index-v7.5-v1.zip` 与新 `version.json`。

### 2. 只更新界面或识别逻辑
先运行 `python desktop_app/build_portable.py`（复用已有离线模型），再运行：
```powershell
python desktop_app/publish_modelscope.py `
  --app-version 1.0.3 `
  --index-version 7.4-v4 `
  --skip-heavy `
  --notes "优化界面与识别流程"
```
上传新 `app-v1.0.3.zip`（和新的 `FF14幻化识别器-v1.0.3.exe`）与新 `version.json`。客户端自更新使用内置 Python 运行 `engine/updater_bin.py`，自动替换单个 `.exe` 并重启。

---

## 五、另一台电脑实测清单

1. **直接把单个 `FF14幻化识别器-v1.0.2.exe` 拷到另一台 64 位 Windows 电脑桌面**（不要带任何附属文件夹）。
2. 双击启动 → 填 DeepSeek Key 保存 → 弹出首次初始化向导（可点「更改目录...」选 D 盘）→ 点击「开始下载」等待 4 个分包校验解压完成 → 自动进入主界面并预热「引擎就绪（纯离线 CPU）」。
3. 拖入或粘贴一张截图测试识别结果与对比图；同时确认桌面上没有任何多余散落文件夹。
4. **安全提醒**：绝不要把魔搭个人访问令牌（`ms-...`）或 DeepSeek API Key（`sk-...`）写入仓库文件、发布包或群聊截图。
