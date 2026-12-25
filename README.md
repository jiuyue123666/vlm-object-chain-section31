# VLM 对象识别一致率（§3.1）

本仓库用 1,000 对已生成的目标图和对抗图复现第 3.1 节的类别 ORC 和攻击失败原因统计。[论文格式表格](section31_tables.pdf)

| 攻击结果 | 样本数量 | 逐图平均类别 ORC（%） |
|---|---:|---:|
| 攻击成功 | 322 | 52.79 |
| 攻击失败 | 678 | 38.11 |
| 全部样本 | 1,000 | 42.83 |

| 失败类型 | 样本数量 | 占比（%） |
|---|---:|---:|
| 对象识别失败 | 500 | 73.75 |
| 其他失败原因 | 178 | 26.25 |
| 失败样本总数 | 678 | 100.0 |

## 实验流程

1. **先生成图注，再评定攻击成功或失败。** 按样本 ID 将目标图与对抗图一一配对。Qwen2.5-VL-7B-Instruct 分别为两张图生成一句最多 20 词的图注，再用同一模型为两段图注的语义相似度打分。分数 ≥ 0.5 记为攻击成功，其余记为失败。每个样本的两段图注、分数和成功标签一起保存。[FOA 分数和图注](results/foa_scores.csv)
2. **从目标图提取对象词，再用 SAM3 分割目标图。** Qwen2.5-VL-7B-Instruct 直接读取目标图，提取最多 8 种清晰可见的具体对象作为 SAM3 文本提示。SAM3 检出后，把同名实例合并为一个类别，得到这张目标图的待检查类别清单。例如，分割出两只狗时，`dog` 只算一个类别。[对象词](Object_Chain_Section31/object_prompts_normalized.json) · [SAM3 分割记录](results/segmentation)
3. **复用第 1 步的两段短图注，逐类判定是否被提及。** Qwen 接收待检查类别和图注文本，分别检查目标图图注与对抗图图注。模型需要从图注里复制能指向该类别的词或短语。同义词和明确的子类也可以匹配。被目标图图注提及的类别标为**关键类别**，被对抗图图注提及的类别标为**已识别**。例如，SAM3 检出了 `person`，图注中的 `skiers` 可以作为提及 `person` 的证据。[逐样本类别证据](results/category_evidence)
4. **计算类别 ORC。** 每张图的 ORC 等于对抗图图注中已识别的类别数除以目标图的全部 SAM3 检出类别数。用第 1 步的成败标签分组后，对逐图 ORC 取平均。样本 `371` 和 `482` 的目标图没有检出类别，因此 ORC 留空，分组均值共覆盖 998 张图。[最终汇总](results/section31.json)
5. **划分失败原因。** 对第 1 步判为攻击失败的样本，只要至少一个关键类别明确未被对抗图图注提及，就归为**对象识别失败**。其余失败样本全部归为**其他失败原因**，其中包括 7 个没有可用关键类别的样本。两类占比都以全部 678 个攻击失败样本为分母。[逐样本标签](results/object_labels.json)

## 用已保存的标签重算

在仓库根目录运行以下命令。Python 3.10 或更新版本即可。

```bash
python3 Object_Chain_Section31/summarize.py results/object_labels.json \
    --output /tmp/section31_recomputed.json
```

[最终汇总](results/section31.json)含分组均值和逐图 ORC。[FOA 分数和图注](results/foa_scores.csv)含两侧短图注、相似度和成功标签。`results/category_evidence/` 保存每个类别的图注依据和 Qwen 原始回复。`results/segmentation/` 保存 SAM3 检出的类别、边框、面积、置信度和 13,017 张二值掩膜。每条实例记录的 `mask` 路径相对于所在样本的 `segmentation.json`。

## 复跑类别判定

将实验使用的原始图像放在仓库根目录的 `resources/target/{0..999}.jpg` 和 `resources/adversarial/{0..999}.png`。准备本地 Qwen2.5-VL-7B-Instruct 权重并将其目录设为 `QWEN_MODEL`。类别判定使用的环境为 Python 3.10、PyTorch 2.6.0、Transformers 4.49.0、Accelerate 1.4.0 和 Pillow。下面的命令复用本仓库保存的图注和 SAM3 检出结果。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    python3 Object_Chain_Section31/label_orc.py \
    --manifest Object_Chain_Section31/full_samples.json \
    --scores results/foa_scores.csv \
    --segmentation results/segmentation \
    --model "$QWEN_MODEL" --device cuda:0 --unit category \
    --output runs/orc_category_full
```

仓库也保存了 [目标图对象词](Object_Chain_Section31/object_prompts_normalized.json) 和 `extract_object_prompts.py`、`segment_objects.py`。如需重新分割，在能加载 SAM3 的环境中用 `segment_objects.py` 读取这份对象词 JSON。正式分割使用 SAM3 0.1.0、BF16、置信度 0.5 和掩膜去重 IoU 0.8。

## 评分记录与来源

输入图片和模型权重由实验者另行提供。

- 正式评测的完整提示词、模型参数和运行指纹已保存。本地模型路径已替换为模型 ID，指纹保留原运行的值。[评分配置](results/foa_evaluation.json)
- 每个样本保留评分器收到的原始回复和两张输入图的 SHA-256。[原始评分回复](results/foa_judgments.json)
- [FOA-Attack 上游项目](https://github.com/jiaxiaojunQAQ/FOA-Attack)
