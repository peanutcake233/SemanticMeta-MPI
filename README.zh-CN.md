# SemanticMeta-MPI

[English](README.md)

SemanticMeta-MPI 研究如何利用分子图、蛋白质序列和生物学注释预测代谢物与蛋白质的相互作用。本仓库提供图与序列基线模型 **GraphSequenceBaseline**，示例指标仅用于验证软件流程。

## 模型

RDKit 生成每个原子的 34 维特征和分子邻接矩阵，图卷积聚合邻居信息。卷积编码器处理蛋白质序列中重叠三肽的 100 维 Word2Vec 向量。自注意力和交叉注意力更新原子表示，随后对有效原子取均值并进行二分类。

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
