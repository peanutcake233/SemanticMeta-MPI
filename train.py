"""训练图和序列基线，并按验证集 AUROC 选择模型。"""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from model import GraphSequenceBaseline
from utils import binary_metrics


def collate(rows):
    atoms, adjacency, proteins, labels = zip(*rows)
    graph = pad_sequence(atoms, batch_first=True)
    sequence = pad_sequence(proteins, batch_first=True)
    edges = torch.zeros(len(rows), graph.size(1), graph.size(1))
    for i, matrix in enumerate(adjacency):
        edges[i, :len(matrix), :len(matrix)] = matrix
    atom_mask = torch.arange(graph.size(1)) < torch.tensor(list(map(len, atoms)))[:, None]
    protein_mask = torch.arange(sequence.size(1)) < torch.tensor(list(map(len, proteins)))[:, None]
    return graph, edges, sequence, atom_mask, protein_mask, torch.tensor(labels).float()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    labels, scores = [], []
    for batch in loader:
        logits = model(*(item.to(device) for item in batch[:-1]))
        scores.extend(logits.sigmoid().tolist())
        labels.extend(batch[-1].tolist())
    return binary_metrics(labels, scores, 0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default='configs/train.json')
    parser.add_argument('--data_file', type=Path, default='outputs/features.pt')
    parser.add_argument('--out_dir', type=Path, default='outputs')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    config = json.loads(args.config.read_text())
    groups = torch.load(args.data_file, map_location='cpu', weights_only=True)
    loaders = {
        split: DataLoader(rows, batch_size=config['batch'], shuffle=split == 'train',
                          collate_fn=collate)
        for split, rows in groups.items()
    }
    model = GraphSequenceBaseline(args.device, dropout=config['dropout']).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out_dir / 'baseline.pt'
    best = -1
    history = []
    for epoch in range(config['epochs']):
        model.train()
        for batch in loaders['train']:
            inputs = [item.to(args.device) for item in batch]
            optimizer.zero_grad()
            logits = model(*inputs[:-1])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, inputs[-1])
            loss.backward()
            optimizer.step()
        metrics = evaluate(model, loaders['validation'], args.device)
        history.append(metrics)
        if metrics['auroc'] > best:
            best = metrics['auroc']
            best_epoch = epoch + 1
            torch.save(model.state_dict(), checkpoint)
    if best < 0:
        raise ValueError('No valid validation checkpoint')
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True))
    results = {'model': type(model).__name__, 'best_epoch': best_epoch,
               'validation': history, 'test': evaluate(model, loaders['test'], args.device)}
    report = json.dumps(results, indent=2, allow_nan=False)
    (args.out_dir / 'metrics.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()
