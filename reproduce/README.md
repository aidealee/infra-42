# 八张 H100 上复现千问混合负载实验

本手册从 **Qwen/Qwen3-235B-A22B-Thinking-2507** 开始。所有测量串行占用同一台 8×H100 80GB NVLink/NVSwitch 节点。先确定模型、算子和 KV 状态，再比较同一模型的 SGLang 非确定模式、全局确定模式与 LLM-42。八卡 GPU 结果待实测。[SOSP 正式版](https://apanwariisc.github.io/publications/sosp-2026-llm42/llm42-sosp26.pdf) · [官方 artifact](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact/README.md)

| 阶段 | 命令入口 | 产物 |
|---|---|---|
| 无卡验收 | `bash scripts/cpu-check.sh` | 固定源码及补丁树、CPU 测试、启动参数与套件预览 |
| 加载与容量 | `gpu-prepare`、`compat --stage load` | 快照及运行时回执、就绪状态、容量与请求结果 |
| 跨批次一致性 | `verify --suite qwen-correctness` | 按模式和形状保存独跑参照、混跑重放、终态和首个分歧 |
| 回滚与 KV | `verify --audit-kv` | 新请求行及新物理槽上的独立重算，各 rank 的验证和释放记录 |
| 性能 | `bench --suite qwen-main`、`qwen-grouping`、`qwen-profile` | 冻结轨迹上的吞吐、延迟、自然回滚、真实分组及单独的验证计时 |
| 汇总 | `report --runs runs/gpu` | 从原始事件及计数重建的 Markdown 与 JSON |

## 1. 准备节点和模型

需要 Linux、NVIDIA 驱动和容器运行时、Docker、Git 及 Hugging Face CLI。为快照预留超过 470.2 GB 的本地磁盘空间，源码、容器、编译缓存与输出另计。按同一 revision 下载权重和 tokenizer。模型目录在容器内只读。

```bash
export MODEL_ROOT=/srv/models
hf download Qwen/Qwen3-235B-A22B-Thinking-2507 \
  --revision 6cbffae6d8e28b986a6b17bd36f42f9fa0f1f0a5 \
  --include '*.safetensors' model.safetensors.index.json config.json generation_config.json \
    'tokenizer*.json' merges.txt vocab.json \
  --local-dir "$MODEL_ROOT/qwen3-235b-thinking-2507"
nvidia-smi -L
nvidia-smi topo -m
bash scripts/container.sh --profile h100-tp8
```

容器脚本以官方构建环境为起点，记录拉取镜像的 RepoDigest。复测可设置 `MIXDET_IMAGE_DIGEST` 指向同一镜像。容器内从 `/workspace` 运行下列命令。每个示例中的 `q` 是 Bash 参数数组。

```bash
q=(--model qwen3-235b-thinking-2507 --profile h100-tp8)
python -m pip install -r requirements-runner.txt
python -m mixdet prepare --engines upstream,project
python -m mixdet gpu-prepare "${q[@]}"
python -m mixdet compat "${q[@]}" --stage load
```

`gpu-prepare` 核验快照分片、权重索引和模型配置，记录设备及运行时，分别构建干净上游与项目源码。正式服务由这两套环境各自启动。`compat` 等待健康检查与预热，实际提交请求。检查运行记录中的模型、TP/EP、FA3、BF16 KV、分组池、接近 16K 的固定预算生成、并发与排队。服务端在上下文末端保留位置，边界成功探针的输入加输出预算为 16,382。[八卡参数](../configs/h100-tp8/common.json) · [快照与文件摘要](../configs/h100-tp8/qwen3-235b-thinking-2507.json)

每张卡约承担 54.74 GiB 均分权重。模型有 94 层、64 个查询头、4 个 KV 头。TP8 时每 rank 仍存 1 个 KV 头，BF16 KV 每槽 48,128 字节，135,168 槽约 6.06 GiB/卡。实际还需容纳复制参数、通信、MoE 临时张量和 CUDA Graph。正式表采用各 rank 的实测容量及加载记录。[千问模型配置](https://huggingface.co/Qwen/Qwen3-235B-A22B-Thinking-2507/blob/6cbffae6d8e28b986a6b17bd36f42f9fa0f1f0a5/config.json) · [上游 KV 分片](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/python/sglang/srt/models/qwen3_moe.py#L434-L446)

## 2. 固定输入，验证输出与 KV

```bash
q=(--model qwen3-235b-thinking-2507 --profile h100-tp8)
python -m mixdet trace "${q[@]}" --suite qwen-main --size full --seed 42
python -m mixdet verify "${q[@]}" --suite qwen-correctness --size full --repeats 3
python -m mixdet verify "${q[@]}" --suite qwen-correctness --audit-kv
```

轨迹使用 Qwen 原生聊天模板，保留思考前缀，记录 tokenizer/模板修订和文件摘要。ShareGPT 取固定数据版本的首轮有效对话，用参考回答分词数确定预算，上限 2,048。在线集按模板化输入长度分层，短组至多 512 token，长组至少 1,024 token，两组各占一半。校准集使用同样的分层，提示与正式样本互不重叠。合成负载直接生成非特殊 token ID。完整档每项主负载 2,048 条，快速档 128 条。已有本地数据可给 `trace` 传 `--dataset-file`，原始文件仍须通过 SHA-256 校验。[固定 ShareGPT 数据](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/192ab2185289094fc556ec8ce5ce1e8e587154ca)

输出比较使用同一模式、同一形状下的独跑参考，跨并发、到达顺序、背景请求及进程重启核对完整原生 IDs、长度、终态与每个已发前缀。全局模式也接受相同检查。SOSP 图 14 的 MoE 对象是 Qwen3-30B-A3B/TP4，论文在全局模式观察到了跨负载分歧。本项目将 235B/TP8 的实际一致率与性能分别列出。[正式版 §5.4](https://apanwariisc.github.io/publications/sosp-2026-llm42/llm42-sosp26.pdf#page=12)

KV 审计使用专用项目实例，先获得未注入参照，再令草稿在窗首、中、末或 EOS 位置失配。独立行从隔离 prefill 开始，用单独的槽和页表重算提交历史。按同一个 rank 比较 94 层的 K/V、下一输入、序长、logits 和后续输出，核对释放范围与槽位复用。每个案例都要有实触发证据。正式性能运行使用 `--llm42-skip-mismatch 100`。单独定位一种形状可给 `verify` 加 `--window-size 64 --group-size 8`。

若出现 MoE 输出分歧，独立运行下面的算子探针。它通过固定上游的外部模型注册接口临时继承真实 Qwen 类，使用真实权重，在总位置数 31、32、33 的三次 prefill 中比较共同因果位置 30。每层保存 gate 摘要、Top‑8 与权重、8/9 名间距、专家输出和 TP 归约输出。每 rank 保存同形状单行投影摘要；DVR 模式还比较独跑与混跑的原生验证 logits、行号和同批前缀长度。若两次验证的行号和同批前缀长度均相同，报告标记该次运行未覆盖分组变化。首次不同的位置记录在 `comparisons.json`，内核观测位于 `operators/moe-rank-*.jsonl`。探针会同步设备和 CPU，耗时单独解读。

```bash
python -m mixdet.moe_probe --mode global
python -m mixdet.moe_probe --mode ready-only --window-size 32 --group-size 8
```

## 3. 系统对照与分组消融

```bash
q=(--model qwen3-235b-thinking-2507 --profile h100-tp8)
python -m mixdet bench "${q[@]}" --suite qwen-main --size full --repeats 3
python -m mixdet bench "${q[@]}" --suite qwen-grouping --size full --repeats 3
python -m mixdet bench "${q[@]}" --suite qwen-profile --size full --repeats 1
python -m mixdet report --runs runs/gpu
```

| 套件 | 条件 |
|---|---|
| `qwen-main` | 干净上游 fast、global、upstream-dvr 与项目 upstream-fill、ready-only。离线使用 ShareGPT、1,024/256、4,096/1,024（输入/输出），闭环 8 条，确定比例 0%、10%、50%、100%。在线用长短混合、自然 EOS、开放式到达，比例 0%、10%、100%。先用独立 fast pilot 校准，再冻结绝对速率的 50%、75%、90% 供全部模式共用。 |
| `qwen-grouping` | 同一修订引擎的两种策略。八并发比较 W/G 为 32/8、32/16、64/8，观察 10% 与 100% 确定流量。十六并发单列短输入实验，允许 16 条真实请求同时进入，用同时/错峰到达测两个 512 位置形状的实际满组率。 |
| `qwen-profile` | 专用项目实例打开 CUDA events，记录验证前向耗时和 NCCL 诊断。主吞吐实验关闭探针与同步计时。 |

主表固定 BF16、FA3、TP8、EP1、DP1、PP1，专家内核选 Triton、A2A 选 none。固定 NCCL Tree/Simple、单 channel，关闭 custom all-reduce、torch symmetric memory 和 FlashInfer all-reduce fusion。服务使用 24 个物理请求行、真实准入 8、解码图上限 8。十六并发短测改用 32 行、准入与解码图上限 16。W32/G16 与 W64/G8 各重放 512 个位置，真实行、部分窗和空行按计数区分。复制结果请保留服务的实际配置、镜像 digest、快照 revision 和源码 tree。[调度准入入口](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/python/sglang/srt/managers/scheduler.py#L2013-L2019)

SOSP §5.1–5.2 的主要 Llama 设置为 W32/G16、每负载 2,048 条。正式版描述 FA3 的 KV split tile 4096 与 multimem AllReduce。本文实验使用固定源码在验证前向显式选择的 `num_splits=1` 和上文的 NCCL 配置。官方 artifact 的 H100 在线脚本默认 W64/G8，完整档为 1,024 条。八卡套件的输出归属本项目的千问实验。[正式版 §4.4–5](https://apanwariisc.github.io/publications/sosp-2026-llm42/llm42-sosp26.pdf#page=8) · [固定 FA3 源码](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/python/sglang/srt/layers/attention/flashattention_backend.py#L817-L823) · [官方在线脚本](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sosp-artifact/7-figure11-12)

## 4. 读取结果与续跑

- **一致性**按模式内相同配置比较，记录分母、失败请求和首个不同位置。项目确定性结果须通过输出及 KV 验收。基线观察到的输出分歧随性能一起报告。
- **吞吐**按第一条请求发送至最后终态的墙钟区间统计，报最终输出 tokens/s、输入加输出 tokens/s 和完成 requests/s。
- **延迟**取首个非空已提交 ID 的可见时间计算 TTFT，并记录端到端延迟和可见块间隔。普通、确定、全部流量分别统计 p50/p95/p99。读取线上结果时同时检查实际提交速率、等待队列和失败数。
- **回滚**区分作废候选、纠正 token、释放槽与额外 decode。窗口末位纠正时净回退可为零。真实验证位置率的分母为验证前向数 × G × W，零次验证时该指标无定义。计数按逻辑实例取一次。
- **运行目录**位于 `runs/gpu`，输入与原始响应在本机保存。续跑给原命令加 `--resume <原运行目录>`。正式报告从轨迹、计划、逐请求事件和计数重建，保留失败格与缺失证据。单独使用快速档时，生成轨迹、验收与测量的档位保持一致。

四卡版本的固定模型、启动脚本和历史实验条件另见[四卡手册](four-h100.md)。
