## 简介
基于 llama.cpp HTP 魔改的 qwen3asr 专属推理框架
注：目前仅适配 SM8750 

## 效果
![全量 308 后端对照（speechio_zh00019）](docs/bench.png)

## 用法
使用 AI 读取docs/NOTES.md

## 致谢
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) **HTP 后端与 HTP kparams 求解器来源**
- [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) **模型与 prompt / 热词构造参考**
- [mattymchen/Qwen3-ASR-1.7B-speculator.dflash2](https://huggingface.co/mattymchen/Qwen3-ASR-1.7B-speculator.dflash2) **投机解码 draft 权重**