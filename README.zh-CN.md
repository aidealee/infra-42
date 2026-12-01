# infra-42

[English](README.md) · **简体中文**

infra-42 在同一台 SGLang 服务器上处理普通请求和确定性请求。普通请求沿用动态组批。对于带有 `is_deterministic` 标记的贪心解码请求，模型先生成一个窗口的候选 token，再用固定形状的前向计算逐个核对。遇到首个分歧时，服务提交匹配前缀和验证得到的纠正 token，释放作废后缀占用的 KV 缓存槽，再从纠正位置继续解码。客户端通过原生 `/generate` 接口流式接收已提交的 token。

正式实验的目标环境是 **单机 8 张 NVIDIA H100 80GB（NVLink/NVSwitch），模型为 Qwen3-235B-A22B-Thinking-2507**。上游引擎和打补丁的项目引擎分别在独立环境中运行，二者基于微软 LLM-42 的同一提交。CPU 验收已通过 44 项测试。千问模型加载、跨批次输出一致性、回滚后的 KV 正确性及八卡性能均待实测。[八卡复现手册](reproduce/README.md) · [SOSP 正式版](https://apanwariisc.github.io/publications/sosp-2026-llm42/llm42-sosp26.pdf) · [微软固定源码](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2)

## 快速开始

### 在 CPU 上检查安装

从干净目录开始，使用 Bash、Git 和 Python 3.11 或 3.12。以下命令安装 CPU 版 PyTorch 和 NumPy。准备源码时会从网络获取上游固定提交。已有包含该提交的本地镜像时，可向 `scripts/cpu-check.sh` 传入 `--source /path/to/llm-42`。

```bash
git clone https://github.com/aidealee/infra-42.git
cd infra-42
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
bash scripts/cpu-check.sh
python -m mixdet serve --model qwen3-235b-thinking-2507 --mode ready-only --dry-run
```

无卡检查使用 CPU 张量和测试样本核对提交与回滚、KV 槽地址、流式前缀、轨迹摘要及指标计算。最后一条命令打印所选模式对应的 `sglang.launch_server` 启动命令。

### 在八张 H100 上处理请求

按复现手册下载指定版本的权重和 tokenizer，准备两套引擎环境，完成模型加载检查。随后在准备好的容器内启动项目引擎。[模型与节点配置](configs/h100-tp8/) · [安装与加载检查](reproduce/README.md)

```bash
python -m mixdet serve --model qwen3-235b-thinking-2507 --profile h100-tp8 --mode ready-only
```

在另一终端用原生文本接口发送一条贪心解码请求。

```bash
curl -sN http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
  -d '{"rid":"example-001","text":"What is 7 times 13?","stream":true,"sampling_params":{"temperature":0,"max_new_tokens":96,"is_deterministic":true}}'
```

对 Qwen 对话消息，先用固定版本 tokenizer 的 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` 生成完整的 `input_ids`，再将其传给 `/generate`，以保留模型的思考前缀。

## 服务模式与实验

| 模式 | 引擎 | 请求处理方式 |
|---|---|---|
| `fast` | 上游 | 所有请求沿用常规动态组批。 |
| `global` | 上游 | 所有请求启用全局确定模式（模式 2），由输出检查实测跨批次一致性。 |
| `upstream-dvr` | 上游 | 启用解码—验证—回滚（模式 3），只验证带标记的请求。 |
| `upstream-fill` | 项目 | 优先验证已就绪的请求，剩余行可接收窗口尚未填满的候选。 |
| `ready-only` | 项目 | 只验证候选已满窗或草稿已结束的请求，空行用占位请求补齐。 |

主配置采用 TP8、EP1、DP1、PP1，权重和 KV 缓存使用 BF16，注意力后端为 FlashAttention-3，上下文长度为 16K。服务最多同时接纳 8 条真实请求，物理请求池有 24 行。主配置每行验证 32 个位置，每组 8 行（W32/G8）。W64/G8 只改变窗口长度，W32/G16 只改变组大小。在并发 8 时，16 行组最多容纳 8 条真实请求。报告记录实际满组次数、填充量和真实 token 占验证位置的比例。

1. **加载模型。** 核对千问快照、八个 rank 的启动情况和服务容量。
2. **核对输出与回滚。** 以同一模式、同一形状下的单请求输出为参照，比较混合批次的输出。注入失配后，用独立重算的结果核对物理 KV 缓存与下一步 logits。
3. **测量服务开销。** 在五种模式下重放相同负载，比较吞吐、延迟和回滚开销。主实验统计自然失配，故障注入和逐层诊断使用专用实例。

完整运行在 `runs/gpu` 下保留输入与配置标识、逐请求事件及计数。[八卡实验命令与指标](reproduce/README.md) · [历史四卡配置与命令](reproduce/four-h100.md)

## 来源与许可

解码—验证—回滚及分组验证来自 Raja Gond、Aditya K Kamath、Ramachandran Ramjee 和 Ashish Panwar 的 SOSP 2026 论文 *LLM-42: Enabling Determinism in LLM Inference with Verified Speculation*。引用 infra-42 实验结果时，请注明仓库提交号、模型版本、验证形状和实测环境。[SOSP 论文](https://doi.org/10.1145/3830418.3843901) · [官方复现包](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact)

新增代码与文档按 Apache-2.0 发布，上游文件保留原有版权声明和许可。仓库分发配置、补丁和脚本。模型权重及实验数据从各自来源获取。[许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)
