# FF14 幻化装备识别器（FF14-Glamour-ID）

把一张《最终幻想14》角色截图丢进桌面端，自动拆出头部、上衣、手部、下装、鞋靴五个部位，给出 Top-3 候选装备和游戏内素模对比图。还能按装备名或外观描述查找真·同模装备与相似版型平替。适合想查路人穿搭、核对幻化，或者找同款替代装备的玩家。

![界面与特性](docs/images/04_ui_and_highlights.png)

## 能做什么

- 支持整套识别或指定单部位；可拖入截图、按 `Ctrl+V` 粘贴剪贴板图片，或选择本地图片。
- 本地 CPU 完成 ViTPose 裁剪、文字与视觉特征检索；只把必要的图片和文字发给用户自己配置的视觉模型 API。
- 对遮挡部位给出 `occluded` / `hard_to_identify` 提示，不把看不清的部位硬猜成确定答案。
- 结合染色、不可染装备降权和 3×3 素模九宫格视觉精排，输出 Top-3 与可打开的对比图。
- 「同模平替」页支持装备名实时联想、中文外观描述跨部位搜索，并把真·同模别名与跨模型平替分开列出；结果带可交易、可制作、可染色标签。这个检索走本地特征，不调用 VLM。
- 首次启动可自动从 ModelScope 公开数据集补齐离线运行时、模型和五部位装备索引，之后有新版本只需更新索引包。

![真实识别案例](docs/images/03_real_showcase.png)

## 使用方式

面向普通玩家的是 Windows 64 位桌面程序。到 [GitHub Releases](https://github.com/Zheng-Chen-WH/FF14-Glamour-ID/releases) 下载 `FF14-Glamour-ID-v*.exe`，双击后按向导操作：

1. 填入自己的 DeepSeek API Key；使用其他 OpenAI 兼容接口时，可在设置中修改 API 地址和模型名。
2. 首次运行按提示选择离线资源目录，等待约 2.2 GB 的运行时、模型与装备索引下载完成。
3. 在「截图鉴定」页拖入或粘贴截图，选择「整套识别」或某个部位，点击「开始鉴定」；也可以切到「同模平替」页按装备名或外观描述搜索。

桌面程序、模型权重和索引包放在 Releases 与 ModelScope，不放进 Git 仓库。

### 离线与联网边界

本地 CPU 负责截取、特征提取、初筛和对比图拼装；识别过程中的“写特征卡”和“九宫格精排”会调用用户自己配置的 VLM 接口。没有配置 API Key 时，只能查看界面，不能完成识别；没有网络时，已下载的模型和索引仍可用于本地步骤，但在线精排不可用。

## 从源码运行

要求 Windows 64 位、Python 3.12+。UI 进程依赖 PySide6；本地推理依赖 NumPy、Pillow、PyTorch、Transformers 和 safetensors。

```powershell
git clone https://github.com/Zheng-Chen-WH/FF14-Glamour-ID.git
cd FF14-Glamour-ID
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m desktop_app.main
```

从源码启动时，默认把下载的 `runtime/`、`models/`、`data/` 放进仓库根目录。不想让这些大文件落在仓库里，可以先指定数据目录：

```powershell
$env:FF14_GLAMOUR_DATA_DIR = "D:\FF14GlamourData"
python -m desktop_app.main
```

### 跑测试

```powershell
python -m unittest discover -s tests -v
```

测试用临时目录和 mock，不需要模型权重，也不会调用网络或真实 API。

## 识别流程

![识别架构](docs/images/01_architecture.png)

1. **本地裁剪**：ViTPose 定位角色关键点，裁出头、身、手、腿、脚；全遮挡或低置信度时走安全回退。
2. **结构化描述**：用户配置的 VLM 按统一 Schema 记录版型、结构、染色和遮挡状态。
3. **本地检索**：BGE-M3 文本向量、字符 n-gram 与灰度 DINOv3 特征融合，把全量索引压到少量候选；不可染装备颜色不符时会被降权。
4. **视觉精排**：把候选的真实素模图拼成 3×3 九宫格交给 VLM 复核，输出 Top-3、遮挡提示和对比图。

更完整的双数据集评测和费用统计见 [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md)。

## 构建与发布

源码仓库不包含大体积运行时、模型和索引。完整离线目录准备好后，可用以下脚本生成发布物：

```powershell
python desktop_app/build_portable.py
python desktop_app/publish_modelscope.py --skip-heavy
```

`build_portable.py` 默认从 `vendor/runtime/python`、`vendor/runtime/site-packages`、`vendor/models` 取依赖；也可用以下环境变量分别指向本机已准备好的目录：

| 环境变量 | 含义 |
| --- | --- |
| `FF14_GLAMOUR_RUNTIME_PYTHON_DIR` | 便携 CPU Python 运行时目录（含 `python.exe`） |
| `FF14_GLAMOUR_RUNTIME_SITE_PACKAGES_DIR` | 推理依赖的 `site-packages` 目录 |
| `FF14_GLAMOUR_VISION_MODELS_DIR` | DINOv3 与 ViTPose 模型目录 |

BGE-M3 默认从 `%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots` 读取。发布打包、ModelScope 目录约定和更新流程见 [docs/MODELSCOPE_UPDATE_GUIDE.md](docs/MODELSCOPE_UPDATE_GUIDE.md)。

默认更新源在 `desktop_app/version.py` 的 `DEFAULT_MODELSCOPE_REPO` 与 `DEFAULT_UPDATE_URL`。如果你要发布自己的 fork，请把它们改成自己的公开数据集；命名和清单格式见 [docs/MODELSCOPE_UPDATE_GUIDE.md](docs/MODELSCOPE_UPDATE_GUIDE.md)。

`tools/gear_recognize/` 里还保留了 `audit_db.py`、`pack_item_meta.py` 和 `pack_*_index.py` 等建库维护工具。它们不属于运行依赖；需要配合已渲染的 `build/phase*` 产物、`data/gear_index` 或游戏数据使用，路径不合适时通过 `--src` / `--index-root` 等参数指定。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `desktop_app/` | PySide6 桌面端、首次资源下载、自动更新与打包脚本 |
| `tools/gear_recognize/` | 五部位提示词、裁剪、检索、精排、遮挡规则与同模/平替检索 |
| `tests/` | 识别引擎与桌面端的离线单元测试 |
| `docs/` | 评测报告、ModelScope 发布与自动更新说明、宣传图 |
| `requirements.txt` | 源码运行所需 Python 依赖 |

## 隐私与费用

- 软件不内置任何开发者 API Key；Key 只保存在本机 `%LOCALAPPDATA%\FF14GlamourID\config.json`（源码运行同样可读取）。
- 截图裁片、特征描述请求和候选九宫格会发送到用户自己配置的 API；本项目没有自建中转服务器，不会把图片上传到作者的 ModelScope 数据集。
- 识别费用由用户所选 API 的账户按用量结算。评测时点 DeepSeek Flash 的整套五部位成本约 0.03–0.08 元/次，具体取决于输入图片、候选数量、缓存命中和官方价格。
- 公开数据集只承载运行时、模型权重、装备索引和版本清单。

## 许可与致谢

本仓库代码以 [MIT License](LICENSE) 发布。

本地推理使用以下上游模型。本仓库不包含模型权重，下载和使用请遵循各自条款：

| 模型 | 用途 | 协议 |
| --- | --- | --- |
| [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | 多语言文本向量检索 | MIT |
| [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) | 灰阶/彩色视觉特征 | [DINOv3 License](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/blob/main/LICENSE.md)（Meta 自定义条款） |
| [usyd-community/vitpose-base-simple](https://huggingface.co/usyd-community/vitpose-base-simple) | 角色关键点与自动裁剪 | Apache-2.0 |

线上识别默认使用 DeepSeek API；模型与接口的费用、额度及数据处理规则由用户自己的 DeepSeek 账户和官方条款约束。

## 游戏版权声明

本项目为非盈利玩家自制工具，与 SQUARE ENIX 及盛趣游戏无关；《最终幻想14》相关名称与游戏图像版权归 SQUARE ENIX 所有。
