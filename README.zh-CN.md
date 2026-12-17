# SemanticMeta-MPI

[English](README.md)

SemanticMeta-MPI 研究如何利用分子图、蛋白质序列和生物学注释预测代谢物与蛋白质的相互作用。

## 模型

代谢物结构：使用 RDKit 从 SMILES 构建分子图，提取 34 维原子特征和邻接矩阵。

蛋白序列：将氨基酸序列切分为 3-mer，用预训练 Word2Vec 为每个 3-mer 生成 100 维向量。

生物语义：使用冻结的 BioBERT 标签向量表征代谢物和蛋白的定位与疾病注释。分别对匹配到的定位和疾病标签向量取均值，再按定位、疾病的顺序拼接，每侧得到 1536 维语义向量。

相互作用预测：通过注意力和门控机制融合分子图、蛋白序列和语义特征，预测配对是否存在相互作用。

## 安装

使用 Python 3.9 和适配本机硬件的 PyTorch 版本，在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements.txt
```

## 示例数据

[示例表](data/examples.tsv) 包含 100 条合成配对及演示标签，训练、验证和测试分别使用 80、10 和 10 条。自定义数据请使用相同表头的制表符分隔文件。

| 字段 | 取值 |
| --- | --- |
| canonical_smiles | 有效的分子 SMILES |
| protein_sequence | 至少三个氨基酸，所有三肽均在词表中 |
| label | 0 或 1，每个集合均需包含两类 |
| split | train、validation 或 test |

## 预处理和训练

```bash
python prepare_data.py --samples_file data/examples.tsv
python train.py --device cpu --seed 1
```

特征保存在 `outputs/features.pt`。训练脚本读取[训练配置](configs/train.json)，以验证集 AUROC 选择最佳检查点，再评估测试集。权重和指标分别保存在 `outputs/baseline.pt` 和 `outputs/metrics.json`。需要二分类阈值的指标采用 0.5。

## 论文数据集

论文使用 51,957 条配对，其中正例 12,987 条、负例 38,970 条。五折双侧冷启动要求测试集的代谢物和蛋白均未出现在本折训练集及验证集中。HMDB 和 UniProt 提供实体信息和生物学注释。
