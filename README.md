# Qwen4-35B-A3B on Intel Arc Pro B70 32 GB — 实测与引擎适配笔记

> 机器：Intel Arc Pro B70 32 GB（驱动 32.0.101.8976）+ i5-13600KF（6P+8E，仅 AVX2）+ 64 GB DDR4-3200 + Windows 11 专业工作站
> 引擎：llama.cpp **Vulkan** `b12987`（`llama-b12987-bin-win-vulkan-x64.zip`，38,600,609 B）；对照组为 SYCL `b12977`（`1.1.1-dev, commit 1579b0254, Clang 22.1.8`）
> 模型：`unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS（20.5 GB 权重 + 11.5 GB engram）+ `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
> 数据获取日期：2026-12-04 / 2026-12-05。所有数字都是本机实测，命令与原始报错附在文内。

## TL;DR

| 结论 | 数据 |
|---|---|
| 能用吗 | 能。1M 上下文 + 4-bit KV 可加载，**Vulkan 后端 decode 71.6 t/s、prefill 2,246 t/s**（SYCL 只有 58.5 / 541） |
| 换后端值不值 | **值**。同一个 b12987、同一份权重，Vulkan 比 SYCL：prefill **4.2×**、decode **+22%**，显存还少 1.6 GiB |
| 512K 更快吗 | 是，Vulkan ub2048 下 **74.0 t/s** decode、2,180 t/s prefill |
| 还能再快吗 | 就 llama.cpp 而言，换到 Vulkan 后已接近它的天花板：DRAM 34%（3.07 GB × 71.6），瓶颈仍是 40 层 × 240 个小专家 GEMM |
| MTP 加速 | **反向**。装上 2.0 GB draft head 后 47.5 t/s（比不投机慢 24%），且与 1M 显存不可共存 |
| 双并发 | **反向**。`-np 2` 单流 21 t/s、合计 35.7；`-np 4` 单流 16 t/s、合计 52.3（都低于单流 63） |
| 吃满带宽 90% | **做不到**，见第 3 节：batch=1 要吃满 608 GB/s 需要 178 t/s，而卡在 71.6 |
| 量化再高 | Q8（62 GB）能加载但每 token 激活翻倍，预估 8–12 t/s；BF16 112 GB 装不下 |
| 换 XeStrata | **当前版本跑不了**：原生专家 kernel 按 Flash-Next 几何写死，启动即 `native experts: expert geometry is not whole blocks`；0.2.20 也一样（第 4.1 节） |
| 官方 Q4_K 更快吗 | SYCL 上**慢 10 倍**（6.21 t/s，等效 CPU 回退）；**Vulkan 上恢复正常：71.31 t/s**，仍低于 IQ4_XS 的 75.39 |
| 1M 下能更快吗 | **能**。设 `GGML_VK_SUBALLOCATION_BLOCK_SIZE=1048576` 后 1M 的 prefill 从 1,154 → **2,222 t/s（+93%）**、decode 61.6 → 63.4，代价 +1.5 GiB 显存（第 2.5 节） |

## 1. 为什么选 UD-IQ4_XS

32 GB 显存要同时装权重、KV 和计算缓冲。1M 上下文时 KV（q4_0）约 9 GiB、计算缓冲 ~3.5 GiB、预留 0.7 GiB，留给权重的只剩 ~18.6 GB。

| 量化 | 磁盘（权重+engram） | 每 token 激活 | 本机可行性 |
|---|---|---|---|
| UD-IQ4_XS | 20.5 + 11.5 GB | ~2.86 GiB | ✅ 58.5 t/s @1M |
| UD-Q4_K_M | 23.7 + 11.5 GB | ~3.3 GiB | ⚠️ 1M 紧张 |
| UD-Q6_K_XL | 30.5 + 11.5 GB | ~4.4 GiB | ⚠️ 需 CPU 卸载，预估 15–20 t/s |
| UD-Q8_K_XL / Q8_0 | 40.5 / 38.2 + 11.5 GB | ~5.4 GiB | ❌ 权重就超显存 |
| BF16 | 112.8 GB | ~11 GiB | ❌ 显存+内存共 82 GB |

Unsloth 的准确率表（IQ4_XS 95.2% / Q4_K_M 94.4% / Q3_K_XL 94.0%）里 IQ4_XS 反而最高，这也是选它的第二个理由。

## 2. llama.cpp 实测

启动参数（关键部分）：

```
-m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
-ngl 99 -c 1048576 -np 1 -fa on -ctk q4_0 -ctv q4_0
-b 4096 -ub 512                      # 1M 必须 ub<=640；512K 可用 2048
--load-mode mmap --lazy-mode on
-ot per_layer_token_embd=CPU          # 20B engram 表放 CPU/SSD
--jinja --cont-batching
```

| 配置 | decode t/s | prefill t/s | 显存 dedicated |
|---|---|---|---|
| 512K / q4_0 / ub512 / np1 | **63.0** | — | 25,996 MiB |
| 512K / q4_0 / ub1024 | 60.7 | 626.9 | 26,819 MiB |
| 512K / q4_0 / ub2048 | 60.5 | 647.1 | 29,238 MiB |
| 1M / q4_0 / ub512 | 58.5 | 540.6 | 31,420 MiB |
| 1M / q4_0 / ub640 | 58.8 | 545.6 | 32,037 MiB |
| 1M / q8_0 KV | ❌ `cannot allocate 5940 MiB: 26095 MiB already allocated, 5532 MiB usable` | | |
| 1M / ub1024 | ❌ `cannot allocate 6868 MiB: 25923 MiB already allocated, 5657 MiB usable` | | |
| 512K + MTP (draft head, n-max 2) | 47.48（accept 100/195 = 51%） | — | 30,287 MiB |
| 1M + MTP | ❌ `cannot allocate 1388 MiB: 30970 MiB already allocated, 544 MiB usable` | | |
| 1M + `--spec-type ngram-simple` | 58.1（accept 15.6%） | — | — |
| 1M + `-np 2` | 21.3 + 20.9 | — | 起服务时 `n_ctx=262144 slots=2` |
| 1M + `--poll 100` | 62.9（噪声） | — | — |
| 1M 去掉 `-ot`/`--lazy-mode` | 63.8（噪声） | — | — |

MTP 的坑值得单列：`--spec-type draft-mtp` **必须**同时给 `--spec-draft-model <mtp gguf>`，否则实测只有 10.9 t/s（那次没给 draft head，结果无效，见 commit 记录）。给了 draft head、n-max 2 之后是 47.5 t/s，仍然慢于不投机——这个模型上投机解码不划算。

### 2.1 并发与卸载：为什么「多开/多占用」提不了速

想提高吞吐最直觉的两条路——加并发、加 CPU——实测都是负收益：

| 配置 | 单流 | 合计 | 显存 |
|---|---|---|---|
| `-np 1`（基准） | 63.0 | 63.0 | 25,996 MiB |
| `-np 2 -c 1048576`（每槽 524288） | 21.2 / 20.9 | **35.7** | 30,842 MiB |
| `-np 4 -c 1048576`（每槽 262144） | 4 × 16.0 | **52.3** | 30,457 MiB |
| `-ngl 34`（6 层放 CPU） | 26.1 | 26.1 | 22,488 MiB |

结论：这张卡跑这个模型，**总 token 产出被锁在 52–63 t/s**，加槽位不增加总量（权重读取被摊薄，但每步的计算量成倍增加，GPU 本来就在 ~87% 的算力利用率上），把层丢给 CPU 直接腰斩。这不是调度问题，是算力/内核效率问题。

### 2.2 官方 ggml-org Q4_K 对照：慢 10 倍（量化的锅，不是配置的锅）

Unsloth 的 UD-IQ4_XS 专家张量是 IQ4_XS；官方 `ggml-org/Qwen4-35B-A3B-GGUF` 的 Q4_K 是另一种专家类型（3 片：10,948,032 + 27,989,660,224 + 4,897,230,240 B）。同参数、同上下文对比如下：

| 模型 | llama-bench `pp512` | llama-bench `tg64` | server 512K decode |
|---|---|---|---|
| UD-IQ4_XS（专家 IQ4_XS） | **900.59** | **71.47** | 63.0 |
| 官方 Q4_K（专家 Q4_K） | 695.28 | **6.21** | 6.1 |

为了排除「放不下显存 / PLE 卸载」这两条解释，做了 2×2 隔离（ctx 8192、同一台机、同一 b12977）：

| 模型 | `-ot per_layer_token_embd=CPU` | decode | VRAM |
|---|---|---|---|
| IQ4_XS | 有 | 63.41 | 20,599 MiB |
| IQ4_XS | 无 | 63.04 | 20,592 MiB |
| Q4_K | 有 | 6.04 | 21,645 MiB |
| Q4_K | 无 | 6.01 | 21,677 MiB |

`-ot` 在两边都没有可测差异 ⇒ 不是 PLE 放置问题；两者 VRAM 也只差 1 GB。再跑纯 CPU（`-ngl 0`）：

| 模型 | `-ngl 0` decode | `-ngl 99` decode |
|---|---|---|
| IQ4_XS | 9.43 | 63.41 |
| Q4_K | **8.02** | **6.04** |

**Q4_K 在 GPU 上比在 CPU 上还慢**——这是关键证据：b12977 的 SYCL 后端没有能用的 Q4_K 专家 GEMM，实际走的是等效 CPU 回退路径（VRAM 里放着权重却没用上）。所以「换官方 Q4_K 提速」在 SYCL 上不成立，UD-IQ4_XS 就是这台机器上的正解（**但在 Vulkan 上 Q4_K 是正常的，见 2.3**）。

### 2.3 换后端才是真正的提速：Vulkan vs SYCL（同一份 b12987）

先说明来源：这不是「换模型/换参数」，而是同一个 `b12987` 构建的**另一个后端**（`llama-b12987-bin-win-vulkan-x64.zip`，38,600,609 B，14 路分块从 GitHub 拉下来）。Vulkan 后端认出这张卡：

```
ggml_vulkan: 0 = Intel(R) Arc(TM) Pro B70 Graphics (Intel Corporation) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: KHR_coopmat
```

同机、同权重（UD-IQ4_XS）、同 `-ngl 99 -fa on -ctk q4_0 -ctv q4_0 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU`、不带 MTP：

| 后端 | 上下文 | ub | 显存 dedicated | prefill（819 tok） | prefill（2,889 tok） | decode（短） | decode（2,889 深度） |
|---|---|---|---|---|---|---|---|
| SYCL b12977 | 1M | 512 | 31,420 MiB | 540.6 | — | 58.5 | — |
| **Vulkan b12987** | **1M** | **512** | **29,784 MiB** | **1,986** | 1,370.7 | **71.5** | 65.9 |
| **Vulkan b12987** | **1M** | **1024** | 31,640 MiB | **2,246.5** | **2,493.1** | **71.6** | **67.3** |
| Vulkan b12987 | 512K | 2048 | 27,829 MiB | 2,180.5 | 2,429.0 | 74.0 | 69.4 |

`llama-bench`（默认浅上下文）对照，同一份权重、同一次构建：

| 后端 | 模型 | pp512 | tg64 |
|---|---|---|---|
| SYCL | UD-IQ4_XS | 900.59 | 71.47 |
| **Vulkan** | UD-IQ4_XS | **2,018.43** | **75.39** |
| SYCL | 官方 Q4_K | 695.28 | **6.21** |
| **Vulkan** | 官方 Q4_K | **1,888.20** | **71.31** |

三条结论：

1. **prefill 快 3.7–4.6 倍**（821 tok 时 1,986 vs 540；2,889 tok 时 2,493 vs 541 量级），长提示阅读的体感差距最大。
2. **decode 快 22%**（71.6 vs 58.5），而且是**在显存少用 1.6 GiB 的前提下**（29,784 vs 31,420 MiB，ub512）。
3. **SYCL 缺失的 Q4_K 专家路径在 Vulkan 上是好的**（71.31 vs 6.21），所以「官方 Q4_K 慢 10 倍」是后端 bug 的性质，不是模型或量化的问题。

为什么 SYCL 预填这么慢，本文不猜内部原因（没有源码级证据）；能确定的是：同一构建、同一份权重、同一组参数，只换后端，prefill 差 4 倍，所以这不是模型/配置问题。

Vulkan 侧的坑：`bf16: 0`（驱动不报 bf16 支持），但 Qwen4 的 `hc_*` 等张量是 BF16，Vulkan 后端会走软件路径，实测不影响正确性（中文问答与 reasoning_content 都正常）。另外 Vulkan 建图/加载比 SYCL 快（load 12.1s vs 20.1s，mmap 热缓存）。

### 2.4 自己编译并打上游融合 PR：能编、能跑，但只值 +0.7%

「换后端」之外唯一还有理论上限空间的路，是把上游还在 open 状态、专门给 qwen4exp 写的融合 PR 打进来自己编译。结论先说：**融合确实生效了，但收益在噪声边缘。**

素材：base = `b12987` 源码（`codeload` tar.gz，40,289,572 B）；补丁 = `pr33710.diff`（10,464 B，`vulkan : fuse qwen4exp's SIGMOID -> SCALE -> hc_post chain again`）。另一个候选 `pr33682.diff` 只改 `ggml/src/ggml-cuda/*`，对 Vulkan 无用，没有采用。

本机没有 MSVC/VS、没有 Vulkan SDK、没有 cmake，所以整条链子是现搭的：

| 组件 | 用的是 | 说明 |
|---|---|---|
| 编译器 | `llvm-mingw-20261202-msvcrt-x86_64`（Clang 23.1.7，target `x86_64-w64-windows-gnu`） | 173,023,932 B；产物需带 `libc++.dll` / `libomp.dll` / `libunwind.dll` |
| cmake / ninja | Espressif 自带的 3.30.2 / 1.12.1 | 本机唯一现成的 |
| glslc | 从官方 Vulkan SDK 安装包里用 7-Zip 抽出 | `vulkan-sdk.exe` 303,066,832 B；`/S` 静默安装**挂死 1,219.6 s**（exit -1），7-Zip 解开 111 文件，但**只解出 `Bin/`**：`glslc.exe` 5,297,080 B（shaderc v2026.4） |
| Vulkan 头文件 | `KhronosGroup/Vulkan-Headers` 的 `include/vulkan` | codeload tar.gz 3.3 MB |
| `vulkan-1.lib` | `llvm-dlltool` 从 `C:\Windows\System32\vulkan-1.dll` 的 **265 个导出**生成 | 65,782 B；用 `vkEnumerateInstanceVersion` 冒烟验证 → `vulkan 1.4.350` |
| `SPIRV-Headers` | 自写 `SPIRV-HeadersConfig.cmake` 指向 `SPIRV-Headers-main/include` | `ggml-vulkan/CMakeLists.txt:14` 是 `find_package(SPIRV-Headers CONFIG REQUIRED)`，缺了 configure 直接失败 |

其中几个必须记下来的坑：

```powershell
# 1) cpp-httplib 在 MinGW 下编不过：CREATEFILE2_EXTENDED_PARAMETERS / CreateFile2 未声明
#    所有编译单元加 -D_WIN32_WINNT=0x0A00（mingw 头文件按这个宏决定是否声明 Win8+ API）
# 2) 嵌套 shader 生成器（ExternalProject）拿不到 CMAKE_MAKE_PROGRAM 与编译器
#    需要把 CC/CXX 与 ninja 目录放进环境再跑 ninja
# 3) ggml-vulkan 的 shader 生成器只认 glslc，glslang.exe 顶不了
```

构建与产物（`D:\aimodels\build\`）：

```powershell
cmake -S llama.cpp-b12987 -B b12987-vk-fused -G Ninja `
  -DCMAKE_C_COMPILER=...\clang.exe -DCMAKE_CXX_COMPILER=...\clang++.exe `
  "-DCMAKE_C_FLAGS=-D_WIN32_WINNT=0x0A00" "-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00" `
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_CCACHE=OFF `
  "-DSPIRV-Headers_DIR=D:/aimodels/build/spirv-headers/lib/cmake/SPIRV-Headers"
ninja llama-server llama-bench      # 547 步，全量约 12 分钟（含编译 ~230 个 .comp 着色器）
```

同一套 `scripts/ab-bench.ps1`（1M 上下文 / ub 1024 / 1,861 token 提示 / 生成 256 token / 每构建跑两轮）下的三方对照：

| 构建 | prefill 轮1 / 轮2 | decode 轮1 / 轮2 |
|---|---|---|
| 官方 MSVC `b12987` | 2,120.7 / 2,176.5 | 63.0 / 62.6 |
| 本机 Clang `b12987`（未打补丁） | 2,117.3 / 2,160.3 | 63.4 / 63.1 |
| 本机 Clang `b12987` + **pr33710** | 2,091.2 / 2,196.4 | **63.6 / 63.7** |

**补丁确实生效**，不是「打了没编进去」：临时在融合分支里加了 `GGML_VK_TRACE_FUSION` 打印（`ggml-vulkan.cpp`，pattern 命中即打印节点号），单张计算图命中约 43 次（`node=78,152,263,...,5427,5482`），说明 `sigmoid -> scale` 子图被正确识别并融合。

但收益只有 decode **63.2 → 63.65 t/s（+0.7%）**，prefill 在噪声内。原因与 3 节一致：融合省掉的是 elementwise 的 kernel launch，而 decode 的时间几乎全花在 40 层 × 240 个专家 GEMM 上。**自编译这条路对「生成速度飞跃」没有贡献**；想复现可以直接用 `D:\aimodels\build\b12987-vk-{stock,fused}\bin\llama-server.exe`（需同目录的 3 个运行库 DLL）。

### 2.5 1M 上下文下 prefill 腰斩的真相：Vulkan 分配器的子分配粒度（+93%）

**症状**：同一个二进制、同一份权重、同样的 `-ub 1024`，1M 上下文下 prefill 只有 **1,154 t/s**，换成 512K 立刻变成 **2,138 t/s**。一开始被误判成「1M 的 KV 太大拖慢 prefill」。

**先排掉的东西**（都不解释这个差距）：

| 变量 | 结果 |
|---|---|
| `-fa on` / `off` | 1,091–1,177 t/s，无差别 |
| `-ub` 256 / 512 / 640 / 768 / 1024 | 1M 下越大越好，1024 已是上限（1536/2048 会 `Requested buffer size exceeds device buffer size limit`） |
| `-b 4096` / `8192` | 无差别 |
| `GGML_VK_MAX_NODES_PER_SUBMIT=8/32` | 57.3 / 60.5 t/s（都更差） |
| `GGML_VK_FORCE_MMVQ` | 53.2–56.8（更差） |
| `GGML_VK_DISABLE_GDN_CHUNKED` / `FORCE_FA_FLIP` / `DISABLE_MULTI_ADD` / `FORCE_XE_FA` / `FA_SPARSE_DISABLE` / `FORCE_STREAM_K` / `DISABLE_GRAPH_OPTIMIZE` / `DISABLE_DESCRIPTOR_REUSE` | 59.5–62.6，全在噪声内 |
| 把专家层丢回 CPU（`-ot "blk.(0-3)…exps=CPU"`） | 52.1（更差）；10 层 41.7（更差）⇒ 不是显存不够 |

**真正的原因与修法**：显式设置 Vulkan 后端的子分配块大小。

```powershell
$env:GGML_VK_SUBALLOCATION_BLOCK_SIZE = '1048576'   # 1 MiB，任何进程级环境变量都行
```

1M / ub 1024 / 1,861 token 提示 / 256 token 生成 / 两轮：

| 配置 | prefill | decode | 显存 |
|---|---|---|---|
| 默认（未设该变量） | 1,151 / 1,184 | 61.6 / 61.3 | 29,528 MiB |
| **SUBALLOC = 1 MiB** | **2,222 / 2,291** | **63.4 / 63.2** | 31,024 MiB |
| SUBALLOC = 512 KiB | 2,203 / 2,232 | 63.8 / 63.4 | 31,024 MiB |
| SUBALLOC = 256 KiB | 2,148 / 2,226 | 63.8 / 63.4 | 31,025 MiB |
| SUBALLOC = 4 MiB | 2,174 / 2,208 | 63.0 / 63.0 | 31,382 MiB |
| SUBALLOC = 2 MiB | **加载失败** `Device memory allocation of size 4403365120 failed … Requested buffer size exceeds device buffer size limit` | — | — |

⇒ **prefill +93%、decode +3.5%**，代价是显存多占 1.5 GiB（1M 下只剩约 1.7 GiB 余量，别同时开别的吃显存的应用）。2 MiB 会撞上设备的单次分配上限（那个 4.4 GB 的 compute buffer），所以别用 2 MiB。

**为什么**：默认块大小下，靠近 32 GB 显存上限时 Vulkan 分配器对 `compute pp buffers` 的放置走的是慢路径（推测是退到 host-visible/共享内存，实测该档显存占用反而更少 1.5 GiB）。显式给块大小后，四舍五入后的专用分配把 buffer 放回本地显存，prefill 立刻恢复。**这是推断，不是源码确认**；但表格里的因果足够清楚：唯一变量就是这个环境变量，重复两轮稳定。

**顺带纠正**：`1M 上下文 = prefill 必然腰斩` 的说法不成立——那是本机默认分配器的问题，不是 Qwen4 或 1M 的固有代价。

## 3. 带宽账：为什么吃不满


用自写的 `tools/gguf-active.mjs` 读 GGUF 张量表，按 8/256 专家估算每 token 实际读取量：

- MoE 专家 0.52 GiB + attention 0.92 + lm_head/embed 0.71 + dense 0.36 + other 0.35 = **≈ 2.86 GiB/token（3.07 GB）**
- 63 t/s × 3.07 GB ≈ **193 GB/s = 608 GB/s 的 32%**
- 对照稠密模型（Qwen3.8-27B Q4_K_M，16.81 GB/token，25.68 t/s）= **432 GB/s = 71%**

硬件能跑到 432 GB/s，所以不是内存带宽上限。GPU 引擎计数器（1M 配置跑 400 token，decode 60.6）给出直接证据：

```
GPU Engine(*)\Utilization Percentage   峰值 compute 85.7% · copy 90%
GPU Adapter Memory(*)\Dedicated Usage  31,452 MiB
```

GPU 算力几乎跑满而 DRAM 只用三成 ⇒ 瓶颈在 **40 层 × 240 次小专家 GEMM**（每个约 1.7 MB）的 kernel 启动、专家索引与 L2 命中。要真正吃满必须 batch>1；MTP、ngram 投机、双 slot 三条路都试过，全部无效（数据见上表）。

### 3.1 「吃满 90% 带宽」为什么不成立

把账算清楚：

- B70 的显存带宽约 **608 GB/s**（用户实测口径；我先前写的 450 是错的）。
- 90% = **547 GB/s**。
- 这个模型每 token 要读 ≈ **3.07 GB**（见上）。
- 所以在 batch=1 的 decode 里，547 GB/s 对应 **178 t/s**——是现在 63 t/s 的 2.8 倍。

而 batch=1 已经是带宽利用率最高的工况：并发或合批会摊薄每 token 的权重读取，反而让字节/秒下降（实测 4 并发合计只有 52.3 t/s，折算约 52.3 × 3.07 / 4 ≈ 40 GB/s）。换句话说，**「90% 带宽」和「单条对话更快」在这个模型上是互斥的目标**：带宽只在权重读取次数最多的 batch=1 时最高，而那时算力已经先饱和了。

结论：在 llama.cpp b12977 的 **SYCL** 后端上，这条路的物理上限是 **63 t/s（512K）/ 58.5 t/s（1M）**；换到 **Vulkan** 后是 **74.0 / 71.6 t/s**（见 2.3）。折算带宽：71.6 × 3.07 GB ≈ **220 GB/s ≈ 608 的 36%**——比 SYCL 的 32% 高，但离 90% 仍差 2.5 倍。想再上一个台阶只能改内核：XeStrata 是这条思路的下一个候选（第 4 节，结论是暂时不行）。

## 4. XeStrata 换引擎尝试（未成功，含证据）

动机：同一张卡上 XeStrata 跑 Qwen3.8-Flash-Next（125B MoE / 6B 激活）是 92–112 t/s，说明它的 MoE kernel 效率约 2×。

**引擎认识这个模型族**——`strata.exe` 里有 `qwen4exp.expert_count`、`qwen4exp.block_count`、`qwen4exp.expert_used_count`、`qwen4exp.attention.head_count_kv` 等元数据键，报错串里也列了 `(qwen4exp, qwen35moe, qwen3moe, glm5-next)`。Qwen4 与 Flash-Next 共用 `qwen4exp` 架构标记。

**但没有 Qwen4-35B-A3B 的预设**——`app/setup.py` 的模型表只有 qwen=Qwen3.8-Flash-Next、swift、ornith-1.5-35B-A3B、unsloth/Qwen3.6-35B-A3B-MTP、llmjp、glm53 等。

**pack 能造出来**（在 `app/tools` 的副本里操作，未改发行文件）：

```powershell
# 1) 复制工具链，给 tokenizer 补 qwen4 pre-tokenizer（llama.cpp 2026-12 新增的类型）
Copy-Item "$app\tools" D:\aimodels\test\xestrata-tools -Recurse
# 在 strata_tokenizer.py 的 PRE_TYPES 里加：
#   "qwen4": (QWEN35_PATTERN, False, "local patch: qwen35 pattern as a stand-in")

# 2) 造 pack（Qwen4 的 hc_* 张量是 Q8_0，引擎要求 BF16）
$env:STRATA_GGUF_PY = "$app\third_party\main\llama.cpp\gguf-py"
& "$app\python\python.exe" D:\aimodels\test\xestrata-tools\iq_pack.py `
    --gguf D:\aimodels\gguf\qwen4-35b-a3b\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
    --out  D:\aimodels\xestrata\data\packs\qwen4-iq4xs --compat-bf16
```

产物：`index.txt`（788 tensors / 344 served natively / arena 0.44 GiB）、`dense.bin` 473,206,272 B、`native_experts.txt` 2,842 B、tokenizer/（vocab 248320 / merges 247587）。

**卡点**：带 `--pack` 启动 → `strata generate: native experts: expert geometry is not whole blocks`，0.1 秒退出。

原因是几何对不上，而且是写死在引擎里的：

| | XeStrata 0.2.2-1 内核假设 | Qwen4-35B-A3B |
|---|---|---|
| 专家数 / 路由 | 512 专家 / top-10（`--native-router` 帮助原文） | 256 专家 / top-8 |
| hidden / moe_ff | 2560 / 640（`pack_layer.py`：H, FF, NE = 2560, 640, 512） | 2048 / 512 |
| 专家 blob | 固定 1,382,400 B（Q2_0，2,700 B/专家） | 1,703,936 B/专家（IQ4_XS gate/up + Q4_K down） |

所以「换引擎」不是换一个 provider 就能用的，要过这条校验得改引擎的 arena/kernel，不是配置能绕的。这一版（2026-10-24）跑不了。

**「整块整除」假设已被实验否证**：原先猜 `not whole blocks` 指的是 blob 长度不能整除量化 block（`1,703,936 % 136 = 128`、`% 144 = 128`）。于是专门拿官方 Q4_K（**专家张量类型统一**，gate/up/down 全是 Q4_K，每专家 blob = 3 × 589,824 = **1,769,472 B**）重造了 pack：

```
index.txt: 761 tensors, 263 served natively, 0 in extra.bin, arena 0.56 GiB
conversions.json: 122 tensors converted (80 exact, 42 rounded; max |err| 0.00778)
experts.bin: 40 layers, 16.88 GiB
native_experts.txt: 每层 gu_type 12 (Q4_K) / d_type 12 (Q4_K)
```

启动仍是同一条报错，0.1 秒退出：

```
strata generate: native experts: expert geometry is not whole blocks
```

⇒ 与量化类型、整除性都无关，就是引擎的专家 arena 只接受 Flash-Next 几何（512 专家 / H=2560 / FF=640 / blob 1,382,400 B）。**结论：XeStrata 0.2.2-1 无论喂哪种 Qwen4 量化都跑不起来**，要等引擎侧支持（或做 Qwen4 专用 pack 格式）。

另外 `--pack` 模式下还必须显式给 PLE 来源，否则报 `--ple-gguf is required; --no-ple explicitly enables a diagnostic ablation`（pack 不包含 20B engram 表，它留在 GGUF 里）。

### 4.1 为什么「参考 Qwen3.6-35B-A3B」也不行，以及 0.2.20 为什么同样不行

一个自然的想法：XeStrata 明确支持 Qwen3.6-35B-A3B（同为 35B-A3B、256 专家），照着它的走法喂 Qwen4 不就行了？查了源码，答案是不行，而且原因很具体。

- XeStrata `xe0.2.20-1`（2026-11-25 发布，比本机的 0.2.2-1 新一个月）的 `setup.py` 里，**Qwen3.6-35B-A3B 属于 `PLAIN_FAMILIES`**：`"qwen36": {..., "max_context": 262144, "plain": True, "kv_bytes": 23244, "profile": "expert-profile-qwen36.bin", ...}`。
- 同文件第 1462 行的注释把机制写死了：*「The models the engine runs other than Qwen3.8-Flash-Next (src/core/plain_model.cpp: `xestrata-engine --native` with another architecture): one GGUF file each … **no pack and no PLE table**」*——这些模型是**直接读 GGUF** 的，不需要 pack，也不吃 engram。
- 也就是说 Qwen3.6 能用，是因为它走的是 **plain 引擎**（`qwen35moe` 架构）；而 **Qwen4 的架构是 `qwen4exp`，正是 Qwen3.8-Flash-Next 自己的架构**，所以它必然被路由到 Flash-Next 引擎 → 一定要 pack → 专家 arena 的几何被 artifact 写死。
- 证据：`xe0.2.20-1` 的 `src/core/plain_model.cpp`（335,651 B / 6,128 行）里搜 `qwen4` **零命中**；它处理的 `ModelArch` 只有 `Qwen35Moe` / `Qwen3Moe` / `Qwen35` / `Glm5Next` / `SenseNovaLoop` / `Plamo3`。
- 新版内核几何也没放宽：`include/strata/core/expert_source.hpp` 原文 *「THE KERNEL'S GEOMETRY IS FIXED BY THE ARTIFACT (H = 2560, FF = 640, BLOB = 1,382,400)」*；`tools/pack_layer.py` 在 `xe0.2.20-1` 里常量一字未改（`H, FF, NE = 2560, 640, 512`、`assert BLOB_BYTES == 1_382_400`）；`docs/MODELS.md` 的支持列表里也没有 Qwen4。

⇒ **升级到 0.2.20 也不会解决 Qwen4**：plain 引擎不认 `qwen4exp`，Flash-Next 引擎的几何按 Flash-Next 写死。想让 Qwen4 跑在 XeStrata 上，必须等上游加一种新的专家几何（或提供 Qwen4 的专用 pack 格式）——这不是用户侧能配置出来的。

> 线索（**未验证，不作结论**）：上游 issue [MistVVK/XeStrata#92](https://github.com/MistVVK/XeStrata/issues/92) 有用户声称在 B70 + Ubuntu 26.04 上用「Strata SYCL, engine 0.1.73」跑通了 Qwen4-35B-A3B Q4_K_M + MTP（245K/249K prompt、262,144 上下文、INT8 KV），并说「MTP sidecar 的 routed experts 必须转成 Q2_0 S2」。该 issue 0 回应、无 MTP-off 对照，文风像自动生成；且 0.1.73 早于我们实测失败的 0.2.2，与我们读到的源码几何约束冲突，因此只能当线索。


## 5. 复现用到的工具

本目录 `tools/` 下都是只读分析脚本（Node ESM，无依赖）：

| 文件 | 作用 |
|---|---|
| `gguf-meta.mjs` | 读 GGUF 头：arch、层数、头数、原生上下文、量化类型 |
| `gguf-active.mjs` | 读 GGUF 张量表，按角色（专家/attention/dense/embed/engram）统计字节，估算每 token 激活量 |
| `gguf-names.mjs` | 列出张量名/类型/形状（`node gguf-names.mjs <shard> <regex>`），用于比对不同量化的专家类型 |
| `strscan.mjs` | 分块扫描二进制文件里的字符串，打印命中上下文（用于确认引擎支持哪些 arch） |
| `strata-probe.mjs` | 用 `strata.exe --serve` 的文本行协议（`VRAM` / `GEN` / `STOP` / `QUIT`）直接驱动引擎，绕开 Python server |

`scripts/` 下是跑测用的 PowerShell 脚本，路径需按本机改。注意：Windows PowerShell 5.1 读无 BOM 的 UTF-8 脚本会把中文读成 ANSI 导致 `The string is missing the terminator`，所以这些脚本里只写英文和数字；发中文请求要用 `curl --data-binary @body.json`（UTF-8 文件），否则中文会变成 `?`。

## 6. 数据来源与口径

- 模型大小：ModelScope API `unsloth/Qwen4-35B-A3B-GGUF` 的 `repo/files` 清单，逐文件字节数核对（下载后用 curl 的 Content-Length 与 sha256 双重确认）。
- 显存：`Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage'`，单位 MiB；GPU 引擎占用用 `\GPU Engine(*)\Utilization Percentage` 分引擎取峰值。
- decode 速度：`POST /completion`，`n_predict=200`，`timings.predicted_per_second`；同一提示、同一采样参数下对比。
- 所有失败行都是原始报错，未改写。

## License

本仓库的文字与脚本：MIT。模型权重与 llama.cpp / XeStrata 二进制不在本仓库内，遵循各自许可。
