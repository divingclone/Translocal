# Translocal 架构与开发文档

本文档面向希望了解 Translocal 内部实现、自行构建运行环境或扩展模型的开发者。普通用户请直接阅读 [README.md](../README.md)。

## 架构总览

一个 Go 程序（基于 [MyGo](https://mygo.run) 原生界面）负责全部应用逻辑；Python 仅用于运行 vLLM 推理服务本身。

```text
Translocal.exe
 ├─ internal/models     模型注册表：仓库与固定版本、按显卡选量化、提示词、语言、采样默认值、vLLM 参数
 ├─ internal/gpu        通过驱动自带的 NVML 读取显卡与显存（无需 CUDA Toolkit）
 ├─ internal/download   Hugging Face / HF-Mirror 下载：多连接、断点续传、逐文件哈希校验、读取系统代理
 ├─ internal/engine     显存规划、vLLM 命令与隔离环境、Job Object 进程树管理、健康检查与实时指标
 ├─ internal/translate  内置翻译客户端：逐行并发翻译，保留空行与缩进
 ├─ internal/config     便携目录与设置
 └─ internal/app        以上各部分的组合（含版本更新检查），供界面调用
runtime/                便携 Python 3.12 + vLLM（由 tools/buildruntime 生成）
models/                 下载的模型
data/                   设置、编译缓存、日志（需在设置中开启）
```

添加新模型只需在 `internal/models/models.go` 的注册表里增加一条声明。

## 显存管理与自动回退

用户只设一个“显存上限”（默认自动：取模型推荐值，空闲显存不够时自动降低，但不低于模型最低需求）。启动前对照当前空闲显存预检，不足时用中文说明原因和解决办法；上限换算成 vLLM 的 `--gpu-memory-utilization`，由 vLLM 自行测量权重、激活和 CUDA Graph 占用，剩余全部给 KV 缓存。启动后显示 vLLM 实际分配的 KV 容量和满长度并发数，不再维护按模型结构写死的估算公式。

| 模型 | 版本 | 推荐（自动） | 最低 |
| --- | --- | ---: | ---: |
| Hy-MT3 1.8B | NVFP4 / INT4 | 4 / 5 GiB | 2.5 GiB |
| Hy-MT2 1.8B | NVFP4 / INT4 | 4 / 5 GiB | 2.5 GiB |
| Index-Translate 2B | FP4 / FP8 | 8 GiB | 3.5 GiB |

推荐值是吞吐不再随显存增加而提高的最小值（RTX 5090 实测）；此外 Translocal 还给其他程序和 CUDA 上下文留出 1 GiB（大于 25 GB 的显卡留 4%）。所以 4 GB 显卡可以跑 Hy-MT3 / Hy-MT2，6 GB 以上所有模型都能跑。显卡总显存不够某个模型时，模型页直接提示，不再提供下载。

显存上限低于“最低值 + 1 GiB”时自动改用紧凑配置：最多同时处理 64 个请求、每步最多 2048 token。采样缓冲（并发数 × 词表）和 CUDA Graph 随之变小，最低需求降低约 1 GiB；32 并发以下的速度基本不受影响。

vLLM 在显存放不下默认配置时会拒绝启动；Translocal 读出原因，在并发、单次长度为“默认”时自动调整后重新启动，并在本次运行中记住：

- 放下模型和计算缓冲后没有 KV 缓存的空间：改用紧凑配置；首次启动时编译会临时多占约 0.9 GiB，已是紧凑配置时就用刚存下的编译缓存再启动一次；
- Index-Translate 是混合架构（线性注意力 + 全注意力），每个运行中的请求要占一块状态缓存：按 vLLM 报告的容量降低并发；
- 放不下一条完整长度的请求：按 vLLM 估算的长度缩短单次最大长度（不低于 2048）。

接近下限时，vLLM 通过整卡空闲显存推算自身占用，其他程序同时分配显存会带来约 0.3 GiB 的误差，最低值为此留了余量。Index-Translate 的线性注意力状态使用 BF16（模型配置为 FP32）：每个请求的状态缓存减半，推荐显存从 14 GiB 降到 8 GiB，译文差异不超过两次 FP32 运行之间的差异（vLLM 的结果本就随批次组合变化）。

## 启动策略与性能调优

Hy-MT3 / Hy-MT2 NVFP4、INT4 和 Index-Translate 2B FP4 / FP8 可在 **设置 → 性能 → 启动策略** 选择：

- **自动**：Hy-MT3 / Hy-MT2 直接捕获完整 CUDA Graph，省去模型编译；Index-Translate 保留模型编译，各模型都减少了预先捕获的批次尺寸。最大并发、上下文和显存上限仍由各自设置决定。
- **优先吞吐**：使用完整编译和原有的 CUDA Graph 批次尺寸，适合持续批量翻译。开启 Index-Translate 的 MTP 低延迟模式时，服务使用原有的投机解码配置。

## 开发与构建命令

需要 Go 1.27.3+；构建运行环境另需 [uv](https://docs.astral.sh/uv/)。开发时用 `TRANSLOCAL_HOME` 指向项目目录，程序就使用其中的 `runtime/`、`models/`、`data/`。

```powershell
$env:TRANSLOCAL_HOME = (Get-Location).Path
go test ./...                                         # 单元测试（含真实显卡查询和界面渲染）
go run ./tools/buildruntime -out runtime -mirror cn   # 生成运行环境（cn 使用国内镜像）
go run ./tools/buildruntime -out runtime -update      # 更新插件、源码修正和代码包
go run ./tools/dev download index-translate-2b        # 不开窗口下载模型
go run ./tools/dev serve -once index-translate-2b     # 启动服务并翻译示例
go run ./tools/bench -model hy-mt2-1.8b -c 32,256     # 吞吐测试
go run ./tools/package                                # 打包便携 ZIP 到 dist/
go run .                                              # 运行程序
```

调试环境变量：
- `TRANSLOCAL_VLLM_ARGS`：给 vLLM 追加额外命令行参数；
- `TRANSLOCAL_VARIANT=int4` 或 `fp8`：让 RTX 50 等新显卡强制运行面向 RTX 30/40 的变体，便于本地回归测试。

## 便携运行环境构建细节

`tools/buildruntime` 用 uv 安装独立 CPython 3.12，再装入固定版本的 [SystemPanic/vllm-windows](https://github.com/SystemPanic/vllm-windows) 0.32.0 wheel（PyTorch 2.11 cu130）。随后：

- **源码补丁审查**：打上经过审查的源码修正（`sourceFixes`），每条必须恰好匹配一次，换 wheel 版本时构建会失败并要求重新审查；
- **插件安装**：安装 `python/translocal_vllm` 插件；
- **裁剪与 fatbin 瘦身**：裁掉推理用不到的文件（`prune.go`），并用 PE 导入表检查确保没有剩余库依赖被裁掉的 DLL。`torch_cuda.dll` 链接了 cuFFT、cuSPARSE、cuSOLVER，`torch_cpu.dll` 链接了 CUPTI，但文本推理从不调用它们：这四个库换成占位 DLL（`stubdll.go`），只导出剩余库用到的函数名，调用时返回错误码。未签名的 `torch_cuda.dll` 内含 SM75/SM90/SM100/SM103 等非支持架构的 CUDA fatbin，`fatbin.go` 在原地剔除这些架构并将释放的尾部清零（不改变任何 PE 地址和重定位），仅这一项就在 ZIP 中省下约 156 MiB。此外移除推理不使用的 NVRTC、cuDNN 子库、FlashAttention 2、FlashInfer、humming、CUDA Python、`torchvision`（Qwen-VL 辅助函数改用 Transformers 内置的纯 PIL 实现）、gRPC/OpenTelemetry、`pywin32`、`.pyi` 类型存根等，运行环境缩减至约 1.73 GiB（含 156 MiB 零填充尾部），实测吞吐不变；
- **完整性检查**：检查 vLLM 全部源码能编译，确认 CUDA 可用；
- **内存映射代码包与紧凑发行归档**：构建时导入服务和引擎用到的模块（约 5,076 个，含 HTTP 路由与 Serving 模块），把它们的字节码从源码编译进单个文件 `runtime/translocal-code.bin`（`precompile.py`）。打包便携发行版（`tools/package`）时，进一步将展开的 `runtime/` 紧凑归档（`tools/package/compact.go`）：标准库与预编译 `.pyc` 打入无压缩 `runtime/python312.zip`，`Lib/site-packages/` 中的 ~1.4 万个 `.py` 源码、`.dist-info` 元数据及纯 Python 资源打入无压缩 `runtime/translocal-site.zip` 并预生成 `runtime/translocal-site.idx` 索引，预热 Triton 内核打入无压缩 `runtime/triton-kernels.zip`；磁盘上仅保留原生 `.dll`/`.pyd`/`.exe`、`triton` 与 TCC/PTXAS 依赖头文件、`translocal_vllm` 插件及少数路径敏感模板/配置。最终发行版从 ~17,800 个文件降至 **~750 个文件**（ZIP 约 0.82 GiB，减少 95%+ 小文件），解压与删除均为秒级。运行环境里每个 Python 进程启动时由 `_translocal.pth` 把 `translocal-code.bin` 与 zip 索引映射进内存（`translocal_vllm/code_bundle.py`），在保留真实 `__file__` / `__path__` 与 `inspect.getsource()` / `importlib.metadata` / `importlib.resources` 语义的同时，消除 Windows 上逐个打开数千个文件的 I/O 开销。打包前内置自检会校验热/冷/标准库模块源码读取、AOT 源码哈希、`ModelRegistry` 缓存、`torch._dynamo` 后端发现及 `triton_key()` 逐字节一致性；
- **构建期索引与热启动优化**：构建时用 Transformers 自身的扫描器生成模型导出索引与 `packages_distributions()` 缓存（避免每次启动执行 1 万多次文件系统 `stat`），并核对读回结果。随包提供的 vLLM 架构信息另由 vLLM 核对源码哈希。启用 `VLLM_USE_MEGA_AOT_ARTIFACT=1` 与 `VLLM_ENABLE_STARTUP_PLAN=1`（并修正了上游 CUDA Graph 显存重复计费、指纹遗漏 `gpu_memory_utilization`、冷编译临时显存污染及桌面空闲显存波动误判）：使用模型编译的配置热启动从 Mega AOT 缓存约 0.16 秒还原计算图，后续启动直接复用显存规划，跳过冗余显存剖析与二次 CUDA Graph 捕获；
- **并行进程启动与延迟导入**：Windows 上同时启动 API 进程和单 GPU 引擎进程，让两者并行导入 Python 模块，并延迟 `vllm/env_override.py`、`backend_guidance.py`、`kernel_warmup.py` 及 `--language-model-only` 下的多模态模块开销。引擎加载模型期间，API 进程在后台线程并行加载分词器、聊天模板并预导入 FastAPI 路由与 OpenAI Serving 处理器。此外将 Qwen3.5 的 `fused_qk_rmsnorm_rope_gate` Triton 内核封装为 `vllm::` 自定义算子，消除冷编译时 PyTorch `identify_mutated_tensors` 的异常回退（冷编译缩短约 11 秒）；
- **预热 Triton 内核打包**：发布前，在单独的便携目录用新构建的运行库和空的 `data/cache` 启动模型，覆盖自动和优先吞吐策略并完成翻译，再用 `go run ./tools/package -triton-cache <便携目录>/data/cache/t` 打包。CUDA 内核按 Triton 编译器、源码、GPU 架构和参数缓存键匹配；调优记录同时核对显卡型号、计算能力、总显存和驱动版本，本机缓存优先，未命中时自动回退至本机测量。

## Windows 平台专项处理

- **Hy-MT3 / Hy-MT2**：vLLM 0.29 起删除了原生 Hunyuan 实现，改走 Transformers 后端；该后端不能编译，动态 RoPE 还会让 CUDA Graph 捕获失败。插件在 vLLM 的 Llama 实现上补出 Hunyuan（RoPE 后的 QK RMSNorm），恢复编译和 CUDA Graph。
- **Index-Translate**：Qwen3.5 线性注意力在 RTX 50 上默认用 FlashInfer 的 prefill 内核，它需要在用户机器上 JIT 编译（要 CUDA Toolkit 和 Visual Studio），因此改用 Triton/FLA 内核。
- **路径长度**：AOT 缓存使用短目录名和 128 位缓存键，给 PyTorch 嵌套的缓存文件留出空间。程序所在路径过长时，启动前会提示用户换到短路径。
- **进程管理**：vLLM 的引擎进程崩溃后，API 进程在 Windows 上可能一直挂着不退出；监管器通过 Windows Job Object 与引擎崩溃检测及时结束整个进程树，并提取首个异常作为原因展示。
