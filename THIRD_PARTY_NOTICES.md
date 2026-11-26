# 归属与第三方许可

infra-42 的新增代码及文档按 Apache License 2.0 发布，许可证正文随仓库提供。[LICENSE](LICENSE)

## Microsoft LLM-42 与 SGLang

引擎基于 Microsoft LLM-42 提交 `143cb7075d96b756edc3ef44e6f752cb4fcc90e2`，后者包含 SGLang。原始代码、贡献者、版权所有者及文件头声明沿用原项目。下载入口位于 `upstream.lock`。本仓库分发对原引擎的补丁，修改文件含 infra-42 变更声明。补丁涉及请求校验、分组、提交回滚、验证 KV 地址、输出及测量。仓库名称与实现均为独立项目。[固定源码](https://github.com/microsoft/llm-42/tree/143cb7075d96b756edc3ef44e6f752cb4fcc90e2) · [上游根许可证](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/LICENSE)

SGLang 原版权声明为 Copyright 2023–2024 SGLang Team。部分固定提交的 DVR 文件在文件头标有 Microsoft MIT 许可，下文保留该许可。GPU 阶段本地构建上游 sgl-kernel 时，其随附的第三方声明及各组件自身的许可继续适用。本仓库发布源码差异和构建入口。[DVR 文件头](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/python/sglang/srt/llm42/llm42_worker.py#L1-L3) · [内核第三方声明](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/sgl-kernel/THIRDPARTYNOTICES.txt)

### MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## 模型、数据与容器

八卡配置引用 Qwen 团队的 Qwen3-235B-A22B-Thinking-2507 固定修订。该快照采用 Apache License 2.0。本仓库提供其标识、参数与文件校验值。模型、词表和聊天模板由 Qwen 发布。[固定模型许可证](https://huggingface.co/Qwen/Qwen3-235B-A22B-Thinking-2507/blob/6cbffae6d8e28b986a6b17bd36f42f9fa0f1f0a5/LICENSE)

公开仓库包含模型标识、配置、下载摘要和运行脚本。模型权重、tokenizer、聊天模板、ShareGPT 原文和容器镜像由各来源分发，适用各自的许可和访问条款。Meta Llama 使用其社区许可，K2 模型卡标注 Apache-2.0 并附使用条款，ShareGPT 数据卡给出其分发说明。NVIDIA、Microsoft、Meta 等名称用于标识技术和模型。[Llama 来源](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) · [K2 来源](https://huggingface.co/IFM/K2-Think-V2) · [ShareGPT 数据卡](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered) · [官方容器入口](https://github.com/microsoft/llm-42/blob/143cb7075d96b756edc3ef44e6f752cb4fcc90e2/run_container.sh)
