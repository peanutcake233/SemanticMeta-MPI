"""从示例表生成分子图和蛋白质序列特征。"""
import argparse
import csv
from pathlib import Path

import torch
from gensim.models import Word2Vec

from semantic_features import mol_features, seq_to_kmers, get_protein_embedding


def prepare(samples, word2vec):
    vectors = Word2Vec.load(str(word2vec))
    groups = {'train': [], 'validation': [], 'test': []}
    seen = set()
    with samples.open(encoding='utf-8-sig', newline='') as handle:
        for number, row in enumerate(csv.DictReader(handle, delimiter='\t'), 2):
            smiles = row['canonical_smiles'].strip()
            sequence = row['protein_sequence'].strip().upper()
            split = row['split']
            if split not in groups or row['label'] not in ('0', '1'):
                raise ValueError(f'Invalid split or label on line {number}')
            if (smiles, sequence) in seen:
                raise ValueError(f'Duplicate pair on line {number}')
            seen.add((smiles, sequence))
            atoms, adjacency = mol_features(smiles)
            kmers = seq_to_kmers(sequence)
            if atoms is None or not len(atoms) or not kmers:
                raise ValueError(f'Invalid structure or sequence on line {number}')
            try:
                protein = get_protein_embedding(vectors, kmers)
            except KeyError as error:
                raise ValueError(f'Unknown 3-mer on line {number}: {error}') from error
            groups[split].append((torch.from_numpy(atoms), torch.from_numpy(adjacency),
                                  torch.from_numpy(protein), int(row['label'])))
    for split, rows in groups.items():
        if {row[-1] for row in rows} != {0, 1}:
            raise ValueError(f'{split} requires both labels')
    return groups


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples_file', type=Path, default='data/examples.tsv')
    parser.add_argument('--word2vec_model', type=Path, default='resources/word2vec_30.model')
    parser.add_argument('--output_file', type=Path, default='outputs/features.pt')
    args = parser.parse_args()
    groups = prepare(args.samples_file, args.word2vec_model)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(groups, args.output_file)
    print({name: len(rows) for name, rows in groups.items()})
