# SemanticMeta-MPI

[简体中文](README.zh-CN.md)

SemanticMeta-MPI studies metabolite–protein interactions using molecular graphs, protein sequences and biological annotations. This repository demonstrates the graph and sequence components with **GraphSequenceBaseline**, a binary classifier. Its example scores illustrate the software workflow only.

## Model

RDKit supplies 34 features per atom and the molecular adjacency matrix. Graph convolution aggregates neighboring atoms. A convolutional encoder processes 100-dimensional Word2Vec embeddings of overlapping protein 3-mers. Self-attention and cross-attention update the atom representations before masked mean pooling and classification.

## Installation

Use Python 3.9 and a PyTorch build compatible with your hardware. Run from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Example data

The [example table](data/examples.tsv) contains 100 synthetic pairs with illustrative labels, split into 80 training, 10 validation and 10 test rows. For custom data, use a tab-separated file with the same header.

| Column | Value |
| --- | --- |
| canonical_smiles | Valid molecular SMILES |
| protein_sequence | At least three amino acids, with all 3-mers in the vocabulary |
| label | 0 or 1, with both classes in each split |
| split | train, validation or test |

## Preprocessing and training

```bash
python prepare_data.py --samples_file data/examples.tsv
python train.py --device cpu --seed 1
```

Preprocessing writes `outputs/features.pt`. Training uses [these settings](configs/train.json), selects the checkpoint with the highest validation AUROC and evaluates it on the test split. The checkpoint and metrics are saved as `outputs/baseline.pt` and `outputs/metrics.json`. Threshold-dependent metrics use 0.5.

## Study dataset

The study used 51,957 pairs (12,987 positive and 38,970 negative) with five double cold-start folds. Test metabolites and proteins were held out of training and validation. HMDB and UniProt supplied entity information and annotations.
