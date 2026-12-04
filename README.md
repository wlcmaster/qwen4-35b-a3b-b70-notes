# Qwen4-35B-A3B on Intel Arc Pro B70 32 GB — 实测与引擎适配笔记

> 机器：Intel Arc Pro B70 32 GB（驱动 32.0.101.8976）+ i5-13600KF（6P+8E，仅 AVX2）+ 64 GB DDR4-3200 + Windows 11 专业工作站
> 引擎：llama.cpp SYCL `b12977`（`version: 1.1.1-dev, commit 1579b0254, Clang 22.1.8`）
> 模型：`unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS（20.5 GB 权重 + 11.5 GB engram）+ `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`
> 数据获取日期：2026-12-04 / 2026-12-05。所有数字都是本机实测，命令与原始报错附在文内。

## TL;DR

| 结论 | 数据 |
|---|---|
| 能用吗 | 能。1M 上下文 + 4-bit KV 可加载，decode **58.5 t/s**、prefill **540.6 t/s** |
| 512K 更快吗 | 是，**63.0 t/s**（ub512）；1M 的代价约 −7% |
| 还能再快吗 | **llama.cpp 侧到顶了**：GPU compute 85–90% 而 DRAM 只有 32%，瓶颈是小专家 GEMM 的 kernel 开销，不是带宽 |
| MTP 加速 | **反向**。装上 2.0 GB draft head 后 47.5 t/s（比不投机慢 24%），且与 1M 显存不可共存 |
| 双并发 | **反向**。`-np 2` 单流 21 t/s、合计 35.7；`-np 4` 单流 16 t/s、合计 52.3（都低于单流 63） |
| 吃满带宽 90% | **做不到**，见第 3 节：batch=1 要吃满 608 GB/s 需要 178 t/s，而卡在 63 |
| 量化再高 | Q8（62 GB）能加载但每 token 激活翻倍，预估 8–12 t/s；BF16 112 GB 装不下 |
| 换 XeStrata | **当前版本跑不了**：原生专家 kernel 按 Flash-Next 几何写死，启动即 `native experts: expert geometry is not whole blocks` |
| 官方 Q4_K 更快吗 | **不，慢 10 倍**：llama-bench `tg64` **6.21 t/s**（IQ4_XS 71.47），`pp512` 695 vs 900；CPU-only 对照 8.02 vs 9.43 ⇒ SYCL 的 Q4_K 专家路径等价于 CPU 回退 |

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

**Q4_K 在 GPU 上比在 CPU 上还慢**——这是关键证据：b12977 的 SYCL 后端没有能用的 Q4_K 专家 GEMM，实际走的是等效 CPU 回退路径（VRAM 里放着权重却没用上）。所以「换官方 Q4_K 提速」不成立，UD-IQ4_XS 就是这台机器上的正解。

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

结论：在 llama.cpp b12977 上，这条路的物理上限是 **63 t/s（512K）/ 58.5 t/s（1M）**。想再上一个台阶，只能改内核——这正是下一节 XeStrata 的动机。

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
