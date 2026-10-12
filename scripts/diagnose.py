"""诊断脚本：谱 / 曲率 / 模体 / 脉冲指标。"""
import argparse

import torch

from ssha.model import SSHAModel
from ssha.diagnosis import diagnose_block
from ssha.utils import set_seed, rate_encode


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--classes", type=int, default=5)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)                      # 结果可复现（原先未固定种子）
    print(f"device: {device}  seed: {args.seed}")

    model = SSHAModel(args.dim, args.N, args.M, args.classes, T=args.T).to(device)
    X = torch.randn(args.N, args.dim, device=device)
    x_seq = rate_encode(X, args.T, gain=2.0)

    model.eval()
    with torch.no_grad():
        _, aux = model(x_seq)
        metrics = diagnose_block(model.block)

    for k, v in metrics.items():
        print(f"{k:>12s}: {v:.4f}")
    print(f"{'spike_v':>12s}: {float(aux['spike_v']):.0f}")
    print(f"{'spike_ve':>12s}: {float(aux['spike_ve']):.0f}")
    print(f"{'spike_e':>12s}: {float(aux['spike_e']):.0f}")


if __name__ == "__main__":
    main()
