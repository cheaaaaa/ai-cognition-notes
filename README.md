# AI Cognition Notes

算法模型学习、源码阅读与 AI 认知文章仓库。

## 这个仓库是做什么的

这个仓库用于持续沉淀两类内容：

- 模型架构、源码实现、训练/推理链路的阅读笔记
- 更长期的 AI 认知文章、方法论、理解框架和实践总结

当前第一批内容围绕 `Longcat Flash` 展开，并保留了与之对应的 `DeepSeekV3` 源码快照，方便文档里的相对链接直接跳转。

## 当前已收录主题

### Longcat Flash 源码阅读

- [Longcat Flash 技术说明](models/transformers/longcat_flash/LONGCAT_FLASH_TECHNICAL_NOTE.zh-CN.md)
- [Longcat Flash MLA 与 DeepSeekV3 技术路线对照](models/transformers/longcat_flash/LONGCAT_FLASH_MLA_VS_DEEPSEEKV3.zh-CN.md)
- [LongcatFlashDecoderLayer 说明](models/transformers/longcat_flash/LONGCAT_FLASH_DECODER_LAYER.zh-CN.md)

### 代码快照

- `models/transformers/longcat_flash/`
- `models/transformers/deepseek_v3/`

这些代码目录被一并镜像进仓库，不只是为了保存源码上下文，也是为了保证现有文档中的相对代码链接在 GitHub 上保持可用。

## 仓库结构

```text
.
├── notes/
│   └── README.md
├── models/
│   └── transformers/
│       ├── longcat_flash/
│       └── deepseek_v3/
├── README.md
├── LICENSE
└── THIRD_PARTY_NOTICES.md
```

- `notes/` 用来放未来更一般化的 AI 认知文章和方法论总结
- `models/transformers/...` 用来放模型相关的源码快照和专题阅读文档

## 许可说明

- 仓库自行撰写的文档与脚手架文件默认采用 `MIT`
- 复制进来的上游源码快照保留原始文件头和原始许可约束，不会因为仓库根部的 `MIT` 而被重新许可

具体边界见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 未来扩展

- 未来的 AI 认知文章会继续放在 `notes/`
- 后续更多模型阅读专题会继续放在 `models/...`
- 如果后续加入实验代码、训练脚本或评测记录，也会优先按专题和模型归档
