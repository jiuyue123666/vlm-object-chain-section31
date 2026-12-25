# VLM 对象识别一致率（§3.1）

本仓库分析 1,000 对已生成的目标图和对抗图。攻击成功标签来自 Qwen2.5-VL-7B-Instruct 对两侧简短图注的语义相似度评判，分数达到 0.5 记为成功。[论文格式表格](section31_tables.pdf)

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

目标图的类别来自 SAM3 检出结果，同一类别计一次。Qwen 根据对抗图图注判断该类别是否被提及。逐图 ORC 为被提及的目标类别数除以该图的目标类别数，表中均值覆盖 998 张有目标类别的图。

关键类别由 SAM3 检出类别与目标图图注中提及的类别取交集。至少一个关键类别明确未被对抗图图注提及时归为对象识别失败。其余攻击失败样本均归为其他失败原因，其中 7 个样本没有可用关键类别。占比的分母为全部 678 个攻击失败样本。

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

FOA 评分阶段对两张图分别要求一句不超过 20 词的描述，再由同一模型评估两段描述的语义相似度。输入图片和模型权重由实验者另行提供。

- 正式评测的完整提示词、模型参数和运行指纹已保存。本地模型路径已替换为模型 ID，指纹保留原运行的值。[评分配置](results/foa_evaluation.json)
- 每个样本保留评分器收到的原始回复和两张输入图的 SHA-256。[原始评分回复](results/foa_judgments.json)[FOA-Attack 上游项目](https://github.com/jiaxiaojunQAQ/FOA-Attack)
