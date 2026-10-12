"""静态图/超图数据加载（占位，按需接入 torch_geometric）。"""
import torch


def load_cora_like(num_nodes=2708, num_features=1433, num_classes=7):
    """生成合成 Cora-like 数据，用于跑通 pipeline。"""
    torch.manual_seed(0)
    X = torch.randn(num_nodes, num_features)
    y = torch.randint(0, num_classes, (num_nodes,))
    return X, y
