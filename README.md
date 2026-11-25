# infra-42

infra-42 为混合请求提供确定性推理服务。在同一组四张 NVIDIA H100 上，普通请求沿用 SGLang 动态批处理，标记为确定性的文本请求在模型验证后提交 token。客户端使用 SGLang 原生 `/generate` 接口。

本项目以微软 LLM-42 的固定提交 `143cb7075d96b756edc3ef44e6f752cb4fcc90e2` 为基础。上游提供解码—验证—回滚、固定形状验证、FA3 和模型执行器。infra-42 修正回滚后的下一输入与结束状态，在同一 worker 中实现两种分组策略，并提供五种模式的配对实验入口。[LLM-42 论文 v2](https://arxiv.org/html/2601.17768v2) · [上游源码](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2) · [四卡实验手册](reproduce/README.md)

| 验证对象 | 首版状态 |
|---|---|
| 固定源码、补丁、CPU 请求与提交逻辑、槽位和协议样例、四卡启动参数 | 已执行无 GPU 验收，命令见下文 |
| Llama-3.1-8B-Instruct 的 NVIDIA H100 运行 | 四卡待测 |
| IFM/K2-Think-V2 权重加载、跨窗一致性与性能 | 已锁定版本、权重摘要和配置，四卡待测 |

## 工作原理

1. **选择请求。** 每个 HTTP 消息携带一条请求。确定性请求使用贪心采样并隔离 prefill，首 token 成为已提交前缀。普通请求可继续动态组批。
2. **验证并提交。** 同一模型的 TP worker 接收 `G × W` 个查询位置，以最后一个已提交 token 为锚点重放。FA3 验证采用单个 KV split。预测一致时提交真实窗口，每个真实输入位置的 KV 由验证前向原槽覆写。
3. **定位分歧。** 提交匹配前缀和第一个纠正 token，丢弃后续候选并按净缩短量回收槽位。窗口末位被纠正时，序列长度可以保持原值，下一轮仍须读入新 token，并重新判断 EOS。SSE 只发送提交后的 IDs。
4. **决定组成员。** `ready-only` 在出现满窗或终止的真实请求时立即验证，空位由 dummy 补足。`upstream-fill` 优先用未满窗的请求补位。两种策略共享缓存池、采样器和输出路径。正常服务关闭人工失配注入。

确定性实验固定权重、输入 IDs、精度、验证形状、GPU 拓扑与软件栈，考察同一请求在不同并发、到达顺序及重启后的完整输出。普通请求与验证前向共享 GPU 时间。两类请求的延迟分别统计。

## 无卡快速开始

需要 Git、Python 3.11 或 3.12、CPU PyTorch 及 NumPy。Windows 可使用 Git for Windows 的 Bash，所有 Python 命令也可在 PowerShell 执行。从仓库根目录运行，源码检出在 `.cache/engines/`，无卡检查使用 CPU 张量和固定响应样例。

```bash
git clone https://github.com/aidealee/infra-42.git
cd infra-42
python -m venv .venv
source .venv/bin/activate      # PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -m mixdet prepare --engines upstream,project
python -m mixdet check --cpu
python -m mixdet serve --model k2-think-v2 --mode ready-only --dry-run
python -m mixdet bench --suite main --model llama31-8b --size quick --repeats 1 --dry-run
```

`prepare` 校验两棵树的 HEAD，并比对应用补丁后应得到的 Git tree。已有固定提交的本地镜像可使用 `--source /path/to/llm-42`。CI 入口为 `bash scripts/cpu-check.sh`。CPU 前向夹具注入一组已知预测，用于检验引擎如何处理预测与 KV 地址。正式启动入口调用真实 `sglang.launch_server`。

## 启动四卡服务

在实验手册中准备固定模型快照、容器与引擎环境后，运行：

```bash
python -m mixdet serve --model llama31-8b --profile h100-tp4 --mode ready-only
```

另一终端运行一条确定性请求。将 `is_deterministic` 改成 `false` 即可在同一实例提交普通流量。

```bash
curl -sN http://127.0.0.1:30000/generate -H 'Content-Type: application/json' \
  -d '{"rid":"example-001","text":"Give one prime number larger than 20.","stream":true,"sampling_params":{"temperature":0,"max_new_tokens":96,"is_deterministic":true}}'
```

服务支持停止 token ID、EOS 和最大生成长度。确定性路径校验会影响提交语义的参数，例如非贪心采样、字符串停止规则、结构化解码或候选 logprobs。设置 `stream:false` 返回完整响应。实验使用服务原生 `output_ids`，从首个非空的已提交 ID 计 TTFT。

## 配置与项目结构

| 位置 | 用途 |
|---|---|
| `upstream.lock`、`patches/engine.patch` | 原版身份与应用于真实 SGLang 源码的修改 |
| `configs/h100-tp4/` | TP4、DP1、PP1，BF16 权重与 KV，FA3，模型及 tokenizer 的固定文件摘要 |
| `mixdet/` | 准备源码、启动服务、生成轨迹、收集原始事件与重建报告 |
| `tests/` | CPU 张量、调度、取消、压力回收、流式提交和结果一致性用例 |
| `scripts/`、`reproduce/` | 无卡验收、容器入口和四卡实验手册 |

默认组大小为 8，窗口大小为 64。更改 `--group-size` 和 `--window-size` 时重启实例，并为该形状另建参照输出。四卡正式对照依次使用干净上游 fast、global、upstream-dvr，以及项目 upstream-fill、ready-only。实际运行会保存配置、原始事件和各次测量，GPU 结果随实验产生。[模型配置](configs/h100-tp4/) · [运行命令及指标定义](reproduce/README.md)

## 引用与许可

Raja Gond、Aditya K Kamath、Ramachandran Ramjee、Ashish Panwar，*LLM-42: Enabling Determinism in LLM Inference with Verified Speculation*，2026，arXiv:2601.17768。复用 DVR 方法和上游实现时请引用原作者，引用本项目的实验时请注明 infra-42 提交号、模型 revision 和运行配置。[论文](https://arxiv.org/abs/2601.17768)

infra-42 新增代码采用 Apache-2.0。上游文件保留各自的版权与许可。权重与数据集由使用者按其来源获取。[项目许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)
