"""DVS-Gesture 数据加载（需自行下载官方数据集）。"""
import torch


def load_dvs_gesture(root="data/DVS-Gesture", T=16):
    """返回占位张量；真实加载请接入官方 h5。"""
    torch.manual_seed(0)
    # [T, N, d] 占位
    return torch.randn(T, 1156, 2), torch.randint(0, 11, (1,))
