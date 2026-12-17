# SemanticMeta-MPI

[简体中文](README.zh-CN.md)

SemanticMeta-MPI uses molecular graphs, protein sequences and biological annotations to predict metabolite–protein interactions.

## Model

**Metabolite structure.** RDKit converts each SMILES string into a molecular graph with a 34-dimensional feature vector for each atom and an adjacency matrix.

**Protein sequence.** The amino acid sequence is split into overlapping 3-mers. A pretrained Word2Vec model maps each 3-mer to a 100-dimensional vector.

**Biological semantics.** Frozen BioBERT embeddings represent localization and disease labels for both metabolites and proteins. For each entity, the model averages the embeddings of matched localization labels and disease labels separately, then concatenates the two averages in that order to form a 1,536-dimensional semantic vector.

**Interaction prediction.** Attention and gating mechanisms combine molecular graph, protein sequence and semantic features to predict whether a metabolite and a protein interact.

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
