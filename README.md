# Translocal

**面向高吞吐优化的 Windows 原生本地翻译工具** —— 基于 vLLM 引擎、自带原生桌面界面与 OpenAI 兼容 API，无需 WSL2、Docker 或配置 Python / CUDA 环境，解压即用。

与常见的单条串行本地推理工具不同，Translocal 针对**高并发吞吐**做了深度优化（持续批处理 Continuous Batching、前缀缓存、FP4 / INT4 / FP8 量化与 CUDA Graph），非常契合**网页全文翻译（如沉浸式翻译）、长文逐行翻译、字幕与文档批量翻译**等需要同时翻译几十上百段文本的场景。

## 主要特性

- **高并发高吞吐**：基于 vLLM 持续批处理，RTX 5090 上 256 并发最高可达 **32,508 tokens/s**，几十段网页正文可以几乎同时完成翻译。
- **开箱即用**：内置独立便携 Python 3.12 + vLLM 运行环境，无需 WSL2、Docker、Visual Studio 或 CUDA Toolkit，删除文件夹即可干净卸载。
- **自动适配显卡与显存**：按显卡架构自动选择最优量化版本；启动前自动检查空闲显存，显存紧张时自动调整并发与上下文，不抢占其他程序显存。
- **内置翻译页 + OpenAI 兼容 API**：提供逐行并发的内置翻译窗口，同时暴露标准 `/v1/chat/completions` 接口（支持可选 API Key 与局域网共享）。
- **国内友好下载**：支持 Hugging Face 与 HF-Mirror 自动切换、多连接断点续传、逐文件哈希校验，自动读取 Windows 系统代理。
- **自动检查更新**：每次启动自动检测 GitHub Releases 新版本并提醒，支持后台驻留托盘与开机自启。

## 支持的模型

按本机显卡架构自动选择对应量化版本，下载后可随时在界面内切换：

| 模型 | 发布方 | 支持语言 | RTX 50 量化 | RTX 30/40 量化 | 下载大小 | 最低显存 | 推荐显存（自动） |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| **Hy-MT3 1.8B** | [腾讯混元](https://github.com/Tencent-Hunyuan/Hy-MT3/blob/main/README_CN.md) | 102 种 | NVFP4 | INT4 | ~1.3–1.4 GB | 2.5 GiB | 4 / 5 GiB |
| **Hy-MT2 1.8B** | [腾讯混元](https://github.com/Tencent-Hunyuan/Hy-MT2/blob/main/README_CN.md) | 38 种 | NVFP4 | INT4 | ~1.3–1.4 GB | 2.5 GiB | 4 / 5 GiB |
| **Index-Translate 2B** | [哔哩哔哩](https://github.com/bilibili/Index-Translate/blob/main/README_zh.md) | 47 种 | FP4 | FP8 | ~3.2 GB | 3.5 GiB | 8 GiB |

> **显存说明**：Translocal 默认会额外为系统和其他程序保留约 1 GiB 显存（> 25 GB 显卡保留 4%）。因此 **4 GB 显存显卡**即可运行 Hy-MT3 / Hy-MT2，**6 GB 及以上显存**可运行全部模型。

## 快速上手

### 系统要求

- **操作系统**：Windows 10 / 11 64 位
- **显卡**：NVIDIA RTX 30 系列或更新的显卡（计算能力 8.0+，至少 4 GB 显存）
- **驱动**：支持 **CUDA 13** 的最新 NVIDIA 显卡驱动

### 安装与运行

1. 前往 [GitHub Releases](https://github.com/divingclone/Translocal/releases) 下载最新的 `Translocal-x.y.z-windows-x64.zip`。
2. **解压到较短的路径**（例如 `D:\Translocal`），不要只单独复制 `Translocal.exe`。
   > 压缩包内包含约 1.7 万个运行环境小文件，强烈建议使用 **7-Zip** 或 **Bandizip** 解压，速度比 Windows 自带解压快得多。
3. 双击运行 `Translocal.exe`。
   > 由于个人开源项目未购买商业代码签名，首次打开可能触发 Windows SmartScreen 提示，点击 **“更多信息 → 仍要运行”** 即可。
4. 在 **“模型”** 页点击下载任意模型（默认自动在 Hugging Face 与 HF-Mirror 国内镜像之间选择）。
5. 下载完成后自动切换到 **“服务”** 页并启动翻译服务。首次启动需要编译计算图，通常耗时数十秒到数分钟；之后会复用本地编译缓存，启动快很多。
6. 服务就绪后即可在 **“翻译”** 页直接翻译文本，或把本地 API 接入浏览器插件与其他工具。

## 典型用例与接入指南

### 1. 网页全文翻译：沉浸式翻译（Immersive Translate）配置

网页翻译往往需要瞬间并发翻译几十上百个段落，非常适合发挥 Translocal 的高吞吐优势。

在沉浸式翻译中进入 **设置 → 翻译服务 → OpenAI（自定义 API / 兼容 OpenAI）**：

| 配置项 | 填写值 | 说明 |
| --- | --- | --- |
| **API Key** | `translocal`（或你启用的密钥） | 本机未开启 API Key 时可填任意非空字符；若在 Translocal 设置中启用了 API Key，请从“服务”页复制填入 |
| **自定义 API 接口地址** | `http://127.0.0.1:18080/v1/chat/completions` | 如修改了端口，请同步替换 `18080` |
| **模型** | `translocal` | 固定填 `translocal`，后续在 Translocal 中切换模型无需修改插件配置 |
| **每秒最大请求数** | `50` ～ `100` | 调高并发，充分吃满 vLLM 的批处理吞吐 |
| **每次请求最大段落数** | `1` | **强烈建议设为 `1`**。专用翻译小模型按单段并发请求翻译最稳定，不会破坏多段分隔符，且 GPU 会自动合并成高吞吐批次 |
| **System Prompt（系统提示词）** | **留空** | 清空默认系统提示词，避免通用聊天指令干扰专用翻译模型，同时让 Hy-MT2/3 的前缀缓存最大化命中 |

#### Prompt（用户提示词）模板

**Hy-MT3 / Hy-MT2** 与 **Index-Translate 2B** 训练时使用的指令模板略有不同，请按当前运行的模型二选一填写到沉浸式翻译的 **Prompt** 中（以下以翻译为中文为例）：

- **使用 Hy-MT3 1.8B / Hy-MT2 1.8B 时**：
  ```text
  将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：

  {{text}}
  ```

- **使用 Index-Translate 2B 时**：
  ```text
  请将以下文本翻译为中文，直接输出翻译结果，不要进行任何解释。

  {{text}}
  ```
  > Translocal 已在服务端默认关闭 Index-Translate 的思考模式（`enable_thinking: false`）并设为官方推荐采样参数，客户端无需额外配置。

> 如需翻译到其他语言或定制更复杂的提示词，可点击模型页的 **“发布介绍”** 查阅对应模型的官方文档。

### 2. 内置文本翻译页

适合临时粘贴大段英文文档、技术资料、字幕文本或日志内容：
- 按行自动并发翻译（最高 256 并发），保留空行与缩进格式，重复行只翻译一次；
- 支持快捷键 `Ctrl + Enter` 快速触发，底部实时显示行数、耗时与生成速度（tokens/s）。

### 3. OpenAI 兼容 API（脚本 / 字幕 / 文档批量翻译）

任何支持 OpenAI `/v1/chat/completions` 协议的客户端（Pot、Bob、PDFMathTranslate、自写脚本等）均可直接接入：

- **Base URL**：`http://127.0.0.1:18080/v1`（在“设置”中开启局域网访问后，可由同网段其他设备通过局域网地址 + API Key 访问）
- **Model**：`translocal`（也支持使用具体模型 ID，如 `hy-mt3-1.8b`、`hy-mt2-1.8b`、`index-translate-2b`）

```bash
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "translocal",
    "messages": [
      {
        "role": "user",
        "content": "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nTranslocal runs translation models locally on Windows with high throughput."
      }
    ]
  }'
```

## 实测吞吐与性能

测试环境：**RTX 5090 / Windows 11 / NVIDIA 驱动 610.88**，显存上限为自动（各模型推荐值）。测试工具 `tools/bench -unique` 通过 OpenAI 兼容 API 并发发送互不相同的中英段落（每档 32～512 条请求），预热一轮后取三轮中位数。

### 输出吞吐（tokens / 秒）

| 模型 | 1 并发 | 8 并发 | 32 并发 | 256 并发 |
| --- | ---: | ---: | ---: | ---: |
| **Hy-MT3 / Hy-MT2 1.8B NVFP4**（4 GiB） | 317 | 2,357 | 7,983 | **32,508** |
| **Index-Translate 2B FP4**（8 GiB） | 303 | 1,619 | 4,037 | **13,697** |
| **Index-Translate 2B FP4（低延迟模式）** | **374** | **2,078** | **4,675** | 9,278 |

- **Hy-MT3 1.8B 与 Hy-MT2 1.8B** 结构相同，显存占用、启动时间与吞吐一致。两者默认开启前缀缓存（共享相同指令前缀）和 4096 token 调度批量，在 32 并发提速约 12%、256 并发提速约 40%。
- **低延迟模式（仅 Index-Translate）**：使用模型自带的 MTP 层进行投机解码，1～32 并发快 15–30%，但在高并发下会增加显存开销并降低总吞吐，因此默认关闭，可在 **设置 → 性能** 中按需开启。
- **启动策略（设置 → 性能）**：默认 **自动** 模式在启动速度与吞吐之间取得平衡；如需长时间大批量连续翻译，可切换为 **优先吞吐**。

### 服务启动用时

在 RTX 5090（默认自动策略，模型已提前下载，计时到首条中译英返回）下的参考用时：

| 模型 | 解压后首次启动 | 后续启动（命中编译缓存） |
| --- | ---: | ---: |
| **Hy-MT3 / Hy-MT2 1.8B NVFP4** | ~26–31 秒 | **~11–13 秒** |
| **Index-Translate 2B FP4** | ~48 秒 | **~17 秒** |

> 首次启动耗时受本机 CPU 性能、杀毒软件首次文件扫描及显卡型号影响，不同机器可能耗时 30 秒到数分钟不等；之后会自动复用本地编译缓存。

## 常见问题

**Q：启动时提示“Windows 已保护你的电脑”（SmartScreen）？**
本项目为开源便携软件，未购买商业代码签名证书。点击提示窗口中的 **“更多信息” → “仍要运行”** 即可。

**Q：打开软件或启动服务提示“路径太长”？**
PyTorch / Triton 编译缓存的嵌套目录较深，受 Windows 260 字符路径限制，请将整个 `Translocal` 文件夹移动到较短路径（例如 `D:\Translocal`）。

**Q：模型下载很慢或连不上 Hugging Face？**
在 **“模型”** 页底部的 **“下载设置”** 中默认选择“自动选择”，连不上 Hugging Face 时会自动回退到 `HF-Mirror 国内镜像`，也可以手动指定镜像源；应用会自动读取 Windows 系统代理（如 Clash、v2rayN）。

**Q：显存不够用或者想一边玩游戏 / 跑其他 AI 工具一边开着翻译？**
在 **“设置 → 性能 → 显存上限”** 关闭“自动”并手动调低显存上限（不低于模型最低要求），重启服务即可。显存紧张时 Translocal 也会自动降低并发或上下文长度以保证稳定运行。

**Q：如何升级或卸载？**
- **升级**：软件每次启动会自动检查新版本，也可在 **“设置 → 关于”** 手动点击“检查更新”。下载新版 ZIP 解压覆盖（保留 `models\` 和 `data\` 目录即可保留已下载模型与配置）。
- **卸载**：退出托盘程序后直接删除整个 `Translocal` 文件夹即可。由于 `runtime\` 内小文件较多，建议按 `Shift + Delete` 跳过回收站删除，或在命令行执行 `rmdir /s /q D:\Translocal`。

## 从源码构建与技术文档

如果你希望自行构建、添加新模型或了解 Translocal 的架构、显存规划、vLLM Windows 适配与启动加速细节，请参阅：

- **[架构与开发文档（docs/architecture.md）](docs/architecture.md)**

快速开发命令（需要 Go 1.27.3+ 与 [uv](https://docs.astral.sh/uv/)）：

```powershell
$env:TRANSLOCAL_HOME = (Get-Location).Path
go test ./...                                         # 运行单元测试
go run ./tools/buildruntime -out runtime -mirror cn   # 构建便携 Python + vLLM 运行环境
go run .                                              # 启动桌面应用
go run ./tools/package                                # 打包便携 ZIP 到 dist/
```

## 致谢与许可

Translocal 基于以下优秀的开源项目与模型构建：

- [vLLM](https://github.com/vllm-project/vllm) 与 [SystemPanic/vllm-windows](https://github.com/SystemPanic/vllm-windows)
- [MyGo](https://mygo.run) 原生跨平台 Go GUI 框架
- 腾讯混元 [Hy-MT3](https://github.com/Tencent-Hunyuan/Hy-MT3) / [Hy-MT2](https://github.com/Tencent-Hunyuan/Hy-MT2)
- 哔哩哔哩 [Index-Translate](https://github.com/bilibili/Index-Translate)

本项目源代码以 [MIT 许可](LICENSE) 发布。便携运行环境中各 Python 包的许可证保留在各自的 `.dist-info` 目录中。各翻译模型遵循其原始许可证：Hy-MT3、Index-Translate 为 Apache-2.0，Hy-MT2 见腾讯混元模型许可。
