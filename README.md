# infra-42

infra-42 在同一台推理服务器上接收普通请求和要求输出可复现的请求。普通请求使用 SGLang 动态组批。确定请求先产生候选，再用同一模型、固定形状的验证前向提交匹配的 token。遇到分歧时，服务回收作废候选的 KV 槽，从纠正后的 token 继续，客户端通过原生 `/generate` 接口读取已提交前缀。

正式实验使用 **单机 8×NVIDIA H100 80GB（NVLink/NVSwitch）和 Qwen3-235B-A22B-Thinking-2507**。项目锁定微软 LLM-42 的完整提交，以两个独立源码环境运行干净上游和本项目补丁。八卡版本已覆盖无 GPU 的源码、请求状态、配置和实验工具验收。千问实际加载、八卡输出一致性、KV 正确性和性能均待 GPU 实测。[八卡实验手册](reproduce/README.md) · [SOSP 正式版](https://apanwariisc.github.io/publications/sosp-2026-llm42/llm42-sosp26.pdf) · [微软固定源码](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2)

## 快速开始

无卡验收需要 Git、Python 3.11/3.12、Bash、CPU PyTorch 和 NumPy。命令从干净工作目录开始，源码准备阶段需要网络。已有固定提交的本地镜像可传给 `scripts/cpu-check.sh --source /path/to/llm-42`。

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

无卡检查在 CPU 张量和固定响应上验证提交、回滚、槽地址、流式前缀、轨迹摘要与指标计算。`--dry-run` 打印计划启动的真实 `sglang.launch_server` 命令。取得八卡后按手册准备固定权重与运行环境，再启动服务。[模型与八卡配置](configs/h100-tp8/) · [安装与运行](reproduce/README.md)

```bash
python -m mixdet serve --model qwen3-235b-thinking-2507 --profile h100-tp8 --mode ready-only
```

在另一终端发一条确定性请求。若使用对话模板，先用固定 tokenizer 的 `apply_chat_template(..., tokenize=True, add_generation_prompt=True)` 生成完整 `input_ids`，保留思考前缀。下面是原生文本接口示例。

```bash
curl -sN http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
  -d '{"rid":"example-001","text":"What is 7 times 13?","stream":true,"sampling_params":{"temperature":0,"max_new_tokens":96,"is_deterministic":true}}'
```

## 服务与实验

| 模式 | 引擎与请求行为 |
|---|---|
| `fast` | 干净上游，所有请求沿动态推理路径执行。 |
| `global` | 干净上游，开启全局确定模式 2，实测全部请求的输出一致性。 |
| `upstream-dvr` | 干净上游，DVR 模式 3，只验证标记请求。 |
| `upstream-fill` | 项目引擎，验证组优先容纳就绪请求，剩余行可接收部分窗口。 |
| `ready-only` | 项目引擎，验证满窗或结束的请求，空行用 dummy 补齐。 |

八卡主配置使用 TP8、EP1、DP1、PP1、BF16 权重与 KV、FA3、16K 上下文。服务准入 8 条真实请求，物理池有 24 个请求行。主形状为每请求 32 个验证位置、每组 8 行。64/8 和 32/16 分别改变窗口和组大小。在真实并发 8 时，16 行组最多有 8 行可放真实请求，报告记录实际满组次数、填充量和有效位置率。确定范围以每种形状的独立输出参照为准。

实验依次检查权重加载、跨批次输出、回滚后的物理 KV 与下一步 logits，然后比较三种上游模式和两种项目调度策略。完整运行保留输入和配置身份、请求级事件及计数。主表使用自然失配，专用实例承担注入与逐层诊断。[八卡实验命令](reproduce/README.md) · [历史四卡配置与命令](reproduce/four-h100.md)

## 来源与许可

Raja Gond、Aditya K Kamath、Ramachandran Ramjee、Ashish Panwar，*LLM-42: Enabling Determinism in LLM Inference with Verified Speculation*，SOSP 2026。确定请求的解码—验证—回滚及分组验证来自 LLM-42。复用本项目实验时请同时注明 infra-42 提交号、模型 revision、服务形状与实测环境。[SOSP 论文](https://doi.org/10.1145/3830418.3843901) · [官方复现包](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact)

新增代码与文档按 Apache-2.0 发布，上游文件保留原有版权和许可。仓库分发配置、补丁和脚本，模型权重及实验数据从各自来源获取。[LICENSE](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)
