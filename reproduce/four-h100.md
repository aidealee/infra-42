# 四张 H100 上复现实验

先用微软固定提交和 Llama-3.1-8B-Instruct 建立上游基线，再在同一节点比较项目引擎，最后验证 IFM/K2-Think-V2。每个服务占用同一台机器的四张卡，TP=4、DP=1、PP=1。不同模式串行运行。原论文与固定 artifact 的请求数、并行度和流量配置存在差异，报告中保留各自的实际设置。[论文 §5](https://arxiv.org/html/2601.17768v2) · [官方 artifact 手册](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact/README.md)

| 实验 | 入口 | 输出 |
|---|---|---|
| 原始图 10 基线 | `bash reproduce/upstream.sh` | 三种上游模式的离线结果和独立服务日志 |
| 同条件基线 | `bench --suite upstream` | 原版 fast、全局确定模式、原版 DVR |
| 扩展模型兼容性 | `compat` | 真实加载、自然 EOS、混合多窗、4K/8K 边界及失败阶段 |
| 输出复现 | `verify` | 每请求原始 IDs、结束原因、首个分歧；单独记录跨模式差异 |
| 真实 KV 抽查 | `verify --audit-kv` | 四个 TP rank 的短探针验证记录，单独运行 |
| 主实验与消融 | `bench --suite main/extended/ablation/profile` | 离线吞吐、在线延迟、验证与回滚计数；profile 单独计 CUDA 时间 |
| 汇总 | `report --runs runs/gpu` | 按模式和负载分组的 Markdown 表及 JSON 明细 |

## 1. 快照、硬件和环境

准备四张 80 GB H100 的 Linux 节点、Git、Docker 与 NVIDIA 容器运行时。宿主机执行 `nvidia-smi -L` 与 `nvidia-smi topo -m` 记录卡型和互联。使用同一 CUDA 设备顺序。模型目录在容器内只读，源码、构建缓存和实验输出放在可写磁盘。

| 模型目录 | 固定 revision | 静态依据 |
|---|---|---|
| `llama31-8b` | `0e9e39f249a16976918f6564b8830bc894c89659` | Llama-3.1-8B-Instruct，32 个查询头、8 个 KV 头，4 个 safetensors 分片。[模型卡](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| `k2-think-v2` | `f86e5d11c501ad19d3b26e66b0ac550fc134c628` | LlamaForCausalLM、YaRN ×2、80 层、64 个查询头、8 个 KV 头，独立聊天模板，EOS 与 PAD 均为 1。[固定配置](https://huggingface.co/IFM/K2-Think-V2/blob/f86e5d11c501ad19d3b26e66b0ac550fc134c628/config.json) |

模型获取示例使用 Hugging Face CLI。Llama 需要先在模型来源处取得访问权限并完成本机登录。K2 的 62 个 FP32 权重分片共约 290.2 GB，BF16 加载后的理想均分权重约 33.8 GiB/卡；65,536 个 BF16 KV 槽约另占 5 GiB/卡，还要为执行工作区及通信留出容量。权重索引与模板按同一 revision 下载。[K2 权重索引](https://huggingface.co/IFM/K2-Think-V2/blob/f86e5d11c501ad19d3b26e66b0ac550fc134c628/model.safetensors.index.json)

```bash
# 四卡宿主机，按各模型阶段取得快照
export MODEL_ROOT=/srv/models
hf download meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659 \
  --include '*.json' '*.safetensors' '*.jinja' --exclude 'original/*' \
  --local-dir "$MODEL_ROOT/llama31-8b"
hf download IFM/K2-Think-V2 \
  --revision f86e5d11c501ad19d3b26e66b0ac550fc134c628 \
  --include '*.json' '*.safetensors' '*.jinja' \
  --local-dir "$MODEL_ROOT/k2-think-v2"
bash scripts/container.sh
```

`container.sh` 解析官方 `lmsysorg/sglang:v0.5.4` 镜像 digest，挂载当前仓库与快照，传递 `MIXDET_IMAGE_DIGEST`。重复实验可把先前的完整 RepoDigest 设为该变量重进容器。若源码从其他操作系统复制而来，可将 `MIXDET_ENGINE_ROOT` 指向 Linux 上新目录，再执行 prepare。GPU 阶段命令均从容器内 `/workspace` 执行。

```bash
python -m pip install -r requirements-runner.txt
python -m mixdet prepare --engines upstream,project
python -m mixdet gpu-prepare --model llama31-8b --profile h100-tp4
```

`gpu-prepare` 校验固定快照逐文件摘要，使用两套隔离环境安装各自源码和 sgl-kernel，实际导入 FA3 接口并记录运行版本及源码路径。记录保存在 `.cache/gpu/h100-tp4-<model>.json`。启动时重新核对拓扑、源码树、快照状态和镜像身份。

## 2. 原始上游与受控基线

```bash
bash reproduce/upstream.sh
python -m mixdet trace --model llama31-8b --size full --seed 42
python -m mixdet bench --suite upstream --model llama31-8b --profile h100-tp4 --repeats 3
```

第一条命令调用原装 `sosp-artifact/6-figure10/run_balanced_benchmark.sh`，使用 TP4、256 个请求、2,048/256 合成负载，保留新目录及服务日志，核对 fast、global 和 10% DVR 三个结果各完成 256 条。也可在干净上游目录手动运行 `sosp-artifact/0-basic/launch_server.sh` 和 `0-basic/client.py` 进入官方快速示例。官方 8B 作业默认 TP1，本手册显式覆盖为 TP4。原始脚本在容器内使用自己选择的端口，运行时请保持容器供该实验独占。[图 10 脚本](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact/6-figure10/run_balanced_benchmark.sh) · [官方服务示例](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact/0-basic)

后两条命令冻结项目 trace 并回放给干净引擎。每个模型独立用固定 tokenizer 生成 ShareGPT 首轮模板输入、参考回答预算和 2,048/256 合成输入。ShareGPT 使用 `192ab2185289094fc556ec8ce5ce1e8e587154ca` 的 `ShareGPT_V3_unfiltered_cleaned_split.json`；trace 校验文件 SHA-256，已下载文件可用 `--dataset-file /path/to/file`。请求标志由稳定 ID 和种子决定，到达时间与标志比例分别生成。manifest 记录模型、模板、数据版本与 token ID 文件摘要。trace 和运行日志可能包含可恢复的用户文本，保持在本地。[固定数据版本](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca)

## 3. 项目版本与 K2 兼容性

```bash
python -m mixdet verify --model llama31-8b --repeats 3
python -m mixdet verify --audit-kv --model llama31-8b
python -m mixdet bench --suite main --model llama31-8b --repeats 3

python -m mixdet gpu-prepare --model k2-think-v2 --profile h100-tp4
python -m mixdet compat --model k2-think-v2
python -m mixdet trace --model k2-think-v2 --size full --seed 42
python -m mixdet verify --model k2-think-v2 --repeats 3
python -m mixdet verify --audit-kv --model k2-think-v2
python -m mixdet bench --suite main --model k2-think-v2 --repeats 3
python -m mixdet bench --suite ablation --model k2-think-v2 --repeats 3
python -m mixdet bench --suite profile --model k2-think-v2 --repeats 1
python -m mixdet report --runs runs/gpu
```

先检查 K2 的固定权重和模板、单次 TP4 前向，再测自然 EOS、跨窗提交、长输入和同请求独跑/混跑。若某阶段失败，用该阶段的 `server.log`、原始返回和输入 revision 定位。K2 模型卡的温度 1.0、vLLM TP8 与本项目的贪心、SGLang TP4 分别记录。[K2 模型卡](https://huggingface.co/IFM/K2-Think-V2/tree/f86e5d11c501ad19d3b26e66b0ac550fc134c628)

`verify` 以 32 条固定请求建立各模式自己的独跑参照，改变到达顺序、并发和背景流量，跨进程重启重放。终端响应数量、完整 token IDs、结束原因与流式提交前缀均要对应。跨执行模式输出差异另存。KV 抽查在专用实例上运行，记录边界层真实 KV 槽摘要与下一输入，用四个 rank 的记录核对前缀保留与纠正。采样式剖析和主吞吐测量分开运行。

## 4. 实验配置

交互服务默认发送增量 IDs。正式 runner 对全部模式统一请求累计原生 IDs，并逐事件检查已发前缀。固定提交会合并慢客户端积压的流事件，累计 IDs 能在这种情况下保留完整输出序列。项目引擎还修正了增量事件合并。客户端始终以真实收到的块和到达时间统计可见延迟。

| 套件 | 请求与对照 |
|---|---|
| main | 离线 0%、10%、50%、100% 的确定性流量；在线 0%、10%、100%。五种模式共用相同模型、输入、标签、预算、到达时间和重复计数。 |
| extended | 离线再测 2%、5%、20%。 |
| ablation | 10% ShareGPT，项目两种策略分别比较 `(G,W)=(1,64),(8,64),(8,32)`。 |
| profile | 10% ShareGPT，用独立 CUDA events 测量验证前向，保留 NCCL 调试日志。 |

`--size quick` 每种负载 128 条，`--size full` 为 4,096 条，trace 和运行命令须选择相同档位。快速检查可运行 `trace --size quick`、`bench --suite upstream --size quick --repeats 1`。离线尽量填满队列，按预算生成。在线使用冻结的泊松到达时间并允许自然 EOS。Llama 比较 12、14、16、18 QPS。K2 先在 fast 模式上校准可持续速率，然后各模式共用其 50%、75%、90% 三档。报告保留实际提交与完成速率，用于判断排队和过载。

所有项目对照共用 BF16 权重及 KV、FA3、page size 1、最大上下文 8,192、16 个运行请求与 65,536 个 KV 槽。设置 NCCL Tree、Simple、单 channel，关闭 custom all-reduce、Torch 对称内存、radix cache、chunked prefill、overlap schedule。查阅 `server-launch.json`、`server-info.json` 及剖析轮各 rank 日志核对生效参数与通信路径。按每实例汇总一次逻辑计数。DVR 正式运行固定 `--llm42-skip-mismatch 100`，对应自然比较。[四卡参数](../configs/h100-tp4/common.json)

## 5. 读取与续跑

每一套实验写入 `runs/gpu/<run-id>/`。每个 cell 保存请求时间表、原始响应事件、起末计数与完成状态。中断后使用原来的参数加 `--resume runs/gpu/<run-id>`。仅复用指纹匹配且有完整证据的成功 cell；新尝试使用新目录。输出摘要可在同机执行 `python -m mixdet report --runs runs/gpu` 重建。

- **一致性**按稳定请求 ID 比较完整序列、长度和终态，列出首个不同位置、缺失与失败。相同配置要求确定性探针完全匹配。
- **吞吐**以最终提交输出 tokens/s 为主，同时报告总 tokens/s、requests/s、总输入和总输出。相对 global 的提升取 `100 × (T/T_global − 1)%`，限于相同轨迹与配置。
- **延迟**使用客户端单调时钟。TTFT 从发送到首个非空已提交 ID，端到端到最终响应完成。分别给出普通请求、确定性请求和全部请求的 p50/p95/p99，可见输出块间隔及每块 token 数。
- **回滚与分组**报告失配窗口、作废候选、纠正 token、净回退和快路径 decode 计数。窗口末位被纠正时净回退可以为零。有效位置率为真实验证 token 数除以 `验证前向次数 × G × W`；零次前向时该比率无定义。干净上游只报告其已有计数。
- **结果范围**由真实运行记录决定。CPU 测试样例和上游发表数字不计入四卡测量。
