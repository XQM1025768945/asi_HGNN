"""评估脚本：能耗 / 脉冲统计 / 软硬模式一致性。"""
import argparse

import torch

from ssha.model import SSHAModel
from ssha.energy import EnergyMeter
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
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)

    model = SSHAModel(args.dim, args.N, args.M, args.classes, T=args.T).to(device)
    model.eval()

    X = torch.randn(args.batch, args.N, args.dim, device=device)
    x_seq = rate_encode(X, args.T, gain=2.0)

    meter = EnergyMeter()
    soft_logits, hard_logits = [], []
    with torch.no_grad():
        for b in range(args.batch):
            lg_soft, aux_soft = model(x_seq[:, b], hard=False)
            lg_hard, aux_hard = model(x_seq[:, b], hard=True)
            # 传入模型真实的脉冲计数（原先传的是 torch.ones(N) 常量，
            # 相当于把所有顶点都算成发放，pJ 与真实活动无关）
            meter.record(aux_hard["spike_v"], aux_hard["spike_e"],
                         aux_hard["spike_ve"], model.block.dim)
            soft_logits.append(lg_soft)
            hard_logits.append(lg_hard)

    soft = torch.stack(soft_logits)
    hard = torch.stack(hard_logits)
    report = meter.report()
    n = args.batch

    print(f"device      : {device}")
    print(f"logits      : {tuple(soft.shape)}  ({args.batch} samples x {args.classes} classes)")
    print(f"soft/hard max abs diff : {float((soft - hard).abs().max()):.6f}")
    print(f"energy      : {report}")
    print("per-sample  : "
          f"pJ={report['pJ'] / n:.4f} "
          f"spikes_v={report['spikes_v'] / n:.2f} "
          f"spikes_e={report['spikes_e'] / n:.2f} "
          f"spikes_ve={report['spikes_ve'] / n:.2f} "
          f"ops={report['ops'] / n:.1f}")


if __name__ == "__main__":
    main()
