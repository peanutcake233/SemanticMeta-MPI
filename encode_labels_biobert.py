import numpy as np
import torch


def encode_texts(texts, tokenizer, model, device, batch_size=64):
    """取每条短文本的 [CLS] 表示，得到形状为 [文本数, 隐藏维度] 的向量。"""
    if not texts:
        return np.zeros((0, model.config.hidden_size), dtype=np.float32)
    all_embeddings = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()  # 形状为 [批大小, 隐藏维度]
        all_embeddings.append(cls_emb)
    return np.concatenate(all_embeddings, axis=0).astype(np.float32)
