import torch
from torch import nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout, device):
        super().__init__()
        self.hid_dim = hid_dim
        self.n_heads = n_heads
        assert hid_dim % n_heads == 0
        self.w_q = nn.Linear(hid_dim, hid_dim)
        self.w_k = nn.Linear(hid_dim, hid_dim)
        self.w_v = nn.Linear(hid_dim, hid_dim)
        self.fc = nn.Linear(hid_dim, hid_dim)
        self.do = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([hid_dim // n_heads])).to(device)

    def forward(self, query, key, value, mask=None, collect_attention=False):
        bsz = query.shape[0]
        Q = self.w_q(query)
        K = self.w_k(key)
        V = self.w_v(value)
        Q = Q.view(bsz, -1, self.n_heads, self.hid_dim // self.n_heads).permute(0,2,1,3)
        K = K.view(bsz, -1, self.n_heads, self.hid_dim // self.n_heads).permute(0,2,1,3)
        V = V.view(bsz, -1, self.n_heads, self.hid_dim // self.n_heads).permute(0,2,1,3)
        energy = torch.matmul(Q, K.permute(0,1,3,2)) / self.scale
        if mask is not None:
            energy = energy.masked_fill(mask==0, -1e10)
        attention = F.softmax(energy, dim=-1)
        x = torch.matmul(self.do(attention), V)
        x = x.permute(0,2,1,3).contiguous()
        x = x.view(bsz, -1, self.n_heads * (self.hid_dim // self.n_heads))
        x = self.fc(x)
        if collect_attention:
            return x, attention
        return x


class Encoder(nn.Module):
    def __init__(self, protein_dim, hid_dim, n_layers, kernel_size, dropout, device):
        super().__init__()
        assert kernel_size % 2 == 1
        self.input_dim = protein_dim
        self.hid_dim = hid_dim
        self.n_layers = n_layers
        self.device = device
        self.scale = torch.sqrt(torch.FloatTensor([0.5])).to(device)
        self.convs = nn.ModuleList([nn.Conv1d(hid_dim, 2*hid_dim, kernel_size, padding=(kernel_size-1)//2) for _ in range(n_layers)])
        self.fc = nn.Linear(protein_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hid_dim)

    def forward(self, protein, mask):
        conv_input = self.fc(protein).permute(0,2,1)  # 转为卷积所需的 [批大小, 隐藏维度, 序列长度]。
        # 每层卷积前清零填充位置，避免批内其他序列的长度影响边界。
        for conv in self.convs:
            conv_input = conv_input.masked_fill(~mask[:, None, :], 0)
            conved = conv(self.dropout(conv_input))
            conved = F.glu(conved, dim=1)
            conved = (conved + conv_input) * self.scale
            conv_input = conved
        conved = conved.permute(0,2,1)
        conved = self.ln(conved)
        return conved


class PositionwiseFeedforward(nn.Module):
    def __init__(self, hid_dim, pf_dim, dropout):
        super().__init__()
        self.fc_1 = nn.Conv1d(hid_dim, pf_dim, 1)
        self.fc_2 = nn.Conv1d(pf_dim, hid_dim,1)
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.do(F.relu(self.fc_1(x)))
        x = self.fc_2(x)
        x = x.permute(0,2,1)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, hid_dim, n_heads, pf_dim, self_attention, positionwise_feedforward, dropout, device):
        super().__init__()
        self.ln = nn.LayerNorm(hid_dim)
        self.sa = self_attention(hid_dim, n_heads, dropout, device)
        self.ea = self_attention(hid_dim, n_heads, dropout, device)
        self.pf = positionwise_feedforward(hid_dim, pf_dim, dropout)
        self.do = nn.Dropout(dropout)

    def forward(self, trg, src, trg_mask=None, src_mask=None, collect_attention=False):
        trg = self.ln(trg + self.do(self.sa(trg, trg, trg, trg_mask)))
        if collect_attention:
            ea_out, cross_attn = self.ea(trg, src, src, src_mask, collect_attention=True)
        else:
            ea_out = self.ea(trg, src, src, src_mask)
            cross_attn = None
        trg = self.ln(trg + self.do(ea_out))
        trg = self.ln(trg + self.do(self.pf(trg)))
        if collect_attention:
            return trg, cross_attn
        return trg


class GraphSequenceBaseline(nn.Module):
    """分子图与蛋白质序列的二分类基线。"""

    def __init__(self, device, hidden=64, dropout=0.1):
        super().__init__()
        self.graph = nn.Linear(34, hidden)
        self.encoder = Encoder(100, hidden, 2, 5, dropout, device)
        self.decoder = DecoderLayer(hidden, 4, 128, SelfAttention,
                                    PositionwiseFeedforward, dropout, device)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, atoms, adjacency, protein, atom_mask, protein_mask):
        neighbors = adjacency + torch.diag_embed(atom_mask.float())
        weights = neighbors / neighbors.sum(-1, keepdim=True).clamp_min(1)
        graph = F.relu(self.graph(weights @ atoms))
        sequence = self.encoder(protein, protein_mask)
        decoded = self.decoder(graph, sequence, atom_mask[:, None, None, :],
                               protein_mask[:, None, None, :])
        pooled = (decoded * atom_mask.unsqueeze(-1)).sum(1) / atom_mask.sum(1, keepdim=True)
        return self.classifier(pooled).squeeze(-1)
