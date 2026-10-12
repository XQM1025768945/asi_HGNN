"""训练脚本：四阶段闭环 + 训练纪律。

按 README/TECHNICAL 的约定实现训练纪律：
  前 30% epoch  —— 冻结 H_logit，只学 W_v / W_e（以及其它连续权重）
  中 40% epoch  —— 每 K epoch 触发一次 structure_surgery，术后 warmup
  后 30% epoch  —— 冻结结构，只精炼权重
另加辅助损失（发放率 / 高阶同步 / 结构稀疏 / 能耗预算），
这些项此前只存在于 ssha/losses.py，训练脚本从未调用。

数据：内建合成转导任务（固定超图 + 随机节点特征），标签是节点特征均值上的
一个固定线性规则，因此模型必须真正学到东西而不是记住单个标签。
"""
import argparse
import time

import torch
import torch.nn.functional as F

from ssha.model import SSHAModel
from ssha.surgery import structure_surgery
from ssha.sinkhorn import apply_sinkhorn_to_node
from ssha.losses import loss_rate, loss_sync, loss_sparse, loss_energy
from ssha.energy import EnergyMeter
from ssha.utils import set_seed, rate_encode


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable -> falling back to cpu")
        return "cpu"
    return device


def make_task(N, dim, classes, seed, gain=2.0, mu_scale=3.0):
    """合成转导任务。

    模型吃进去的是 rate_encode(X, T) 的泊松采样，其每步期望是 sigmoid(gain*X)。
    因此标签必须定义在**同一个量**上，模型才有可能学到：
        y = argmax_c ( mean_n( sigmoid(gain*X) ) @ W_rule[c] )

    关键：必须给每个样本一个共同的节点均值偏移 mu。若 X ~ N(0, I) 且只取
    `sigmoid(gain*X).mean(dim=1)`，节点平均会把信号抹平（sigmoid 关于 0 对称，
    均值恒 ≈ 0.5），实测 64 个样本的标签全是同一类、majority-class 准确率
    就是 1.000 —— 那样 `test_acc` 毫无意义。加入 mu 后节点均值随样本变化，
    标签分布才真正分散。
    """
    g = torch.Generator().manual_seed(seed)
    W_rule = torch.randn(classes, dim, generator=g) / (dim ** 0.5)

    def sample(n, generator):
        mu = mu_scale * torch.randn(n, 1, dim, generator=generator)
        X = mu + torch.randn(n, N, dim, generator=generator)
        rate = torch.sigmoid(gain * X).mean(dim=1)      # [n, dim]
        y = (rate @ W_rule.T).argmax(dim=1)
        return X, y

    return sample, W_rule


def majority_baseline(y):
    """多数类基线：报告 test_acc 时必须同时给出，否则无法判断是否真的学到东西。"""
    counts = torch.bincount(y, minlength=int(y.max()) + 1).float()
    return float(counts.max() / counts.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--classes", type=int, default=5)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--steps-per-epoch", type=int, default=8)
    ap.add_argument("--test-batches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--threads", type=int, default=0, help="0 = leave torch default")
    ap.add_argument("--surgery-every", type=int, default=3)
    ap.add_argument("--w-rate", type=float, default=0.1, help="weight of the spike-rate loss")
    ap.add_argument("--w-sync", type=float, default=0.1, help="weight of the synchrony loss")
    ap.add_argument("--w-sparse", type=float, default=0.01, help="weight of the structure sparsity loss")
    ap.add_argument("--w-energy", type=float, default=0.0, help="weight of the energy-budget loss")
    ap.add_argument("--eval", action="store_true", help="run a final hard-mode (event-driven) eval")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = resolve_device(args.device)
    set_seed(args.seed)
    print(f"[env] device={device} torch={torch.__version__} threads={torch.get_num_threads()}")
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"[env] gpu={p.name} vram={p.total_memory / 1024 ** 3:.1f}GiB")
        torch.cuda.reset_peak_memory_stats()

    model = SSHAModel(args.dim, args.N, args.M, args.classes, args.T).to(device)

    # 阶段 0：Sinkhorn 初始化软超边
    apply_sinkhorn_to_node(model.block.sw)

    sample, _ = make_task(args.N, args.dim, args.classes, args.seed)
    gen = torch.Generator().manual_seed(args.seed + 1)
    test_X, test_y = sample(args.test_batches * args.batch_size, gen)
    probe_X, probe_y = sample(256, torch.Generator().manual_seed(args.seed + 2))
    maj = majority_baseline(test_y)
    print(f"[task] label histogram (256 samples): "
          f"{torch.bincount(probe_y, minlength=args.classes).tolist()}")
    print(f"[task] majority-class baseline on the test set = {maj:.3f} "
          f"(test_acc must clearly exceed this to count as learning)")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    meter = EnergyMeter()

    phase1_end = int(0.3 * args.epochs)
    phase3_start = int(0.7 * args.epochs)
    frozen = False
    t0 = time.time()

    for epoch in range(args.epochs):
        # ---- 训练纪律：阶段切换 ----
        if epoch < phase1_end:
            phase = "warmup(freeze H_logit)"
            want_frozen = True
        elif epoch < phase3_start:
            phase = "surgery"
            want_frozen = False
        else:
            phase = "refine(freeze structure)"
            want_frozen = True
        if want_frozen != frozen:
            model.block.sw.H_logit.requires_grad_(not want_frozen)
            frozen = want_frozen

        model.train()
        tot_loss = tot_acc = tot_n = 0
        n_elems = args.T * args.N * model.M
        for _ in range(args.steps_per_epoch):
            X, y = sample(args.batch_size, gen)
            X, y = X.to(device), y.to(device)
            x_seq = rate_encode(X, args.T, gain=2.0).to(device)

            # 逐图前向（模型持有单一超图结构，批内逐样本累计）
            ce_sum = rate_sum = sync_sum = sparse_sum = energy_sum = 0.0
            for b in range(args.batch_size):
                logits, aux = model(x_seq[:, b], hard=False)
                ce_sum = ce_sum + F.cross_entropy(logits.unsqueeze(0), y[b:b + 1])
                # 用整条时间链的累计脉冲（可微，且不会在"最后一步恰好静默"时归零）
                rate_sum = rate_sum + loss_rate(
                    aux["spike_ve"] / n_elems, model.block.sw.target_rate)
                # s_e 是"发生同步事件的超边数"，必须除以 (T*M) 化成比例；
                # loss_sync 的 cap 文档语义是比例，直接传计数会恒饱和
                sync_sum = sync_sum + loss_sync(aux["spike_e"] / (args.T * max(model.M, 1)))
                # 注意：不能用 H_base 做稀疏正则——H_base 是行 softmax，
                # 其元素均值恒等于 1/M（梯度为零）。必须作用在 H_eff 上。
                sparse_sum = sparse_sum + loss_sparse(aux["H_eff"])
                if args.w_energy > 0:
                    energy_sum = energy_sum + loss_energy(
                        aux["spike_ve"] / n_elems, budget=0.05)
                meter.record(aux["spike_v"].detach(), aux["spike_e"].detach(),
                             aux["spike_ve"].detach(), args.dim)
                tot_acc += int((logits.argmax() == y[b]).item())

            B = args.batch_size
            loss = (ce_sum / B
                    + args.w_rate * rate_sum / B
                    + args.w_sync * sync_sum / B
                    + args.w_sparse * sparse_sum / B)
            if args.w_energy > 0:
                loss = loss + args.w_energy * energy_sum / B

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tot_loss += loss.item()
            tot_n += 1

        # ---- 阶段 2：结构手术 ----
        stats = None
        if phase1_end <= epoch < phase3_start and epoch % args.surgery_every == 0:
            stats = structure_surgery(model.block, epoch, split_grad_thr=None)
            # 手术替换了 Parameter 对象，必须重建优化器
            opt = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad], lr=args.lr)

        # ---- 评测 ----
        model.eval()
        correct = 0
        with torch.no_grad():
            for b in range(args.test_batches):
                lo = b * args.batch_size
                hi = lo + args.batch_size
                xs = rate_encode(test_X[lo:hi].to(device), args.T, gain=2.0)
                for k in range(hi - lo):
                    lg, _ = model(xs[:, k], hard=False)
                    correct += int((lg.argmax() == test_y[lo + k].to(device)).item())
        acc = correct / (args.test_batches * args.batch_size)

        msg = (f"epoch {epoch:03d} [{phase:22s}] loss={tot_loss / tot_n:.4f} "
               f"train_acc={tot_acc / (tot_n * args.batch_size):.3f} test_acc={acc:.3f} "
               f"M={model.M}")
        if stats is not None:
            msg += f" surgery={stats}"
        print(msg)

    # ---- 最终报告 ----
    rep = meter.report()
    n_samples = args.epochs * args.steps_per_epoch * args.batch_size
    print("\n=== training finished ===")
    print(f"epochs={args.epochs} M_final={model.M} "
          f"params={sum(p.numel() for p in model.parameters())} "
          f"wall={time.time() - t0:.1f}s")
    print(f"final test_acc={acc:.3f}  (majority-class baseline={maj:.3f})")
    if device == "cuda":
        print(f"peak gpu mem: {torch.cuda.max_memory_allocated() / 1024 ** 2:.1f} MiB "
              f"(reserved {torch.cuda.max_memory_reserved() / 1024 ** 2:.1f} MiB)")
    print(f"per-sample energy: pJ={rep['pJ'] / n_samples:.4f}  "
          f"spikes_v={rep['spikes_v'] / n_samples:.2f}  "
          f"spikes_e={rep['spikes_e'] / n_samples:.2f}  "
          f"spikes_ve={rep['spikes_ve'] / n_samples:.2f}  "
          f"ops={rep['ops'] / n_samples:.1f}")

    if args.eval:
        model.eval()
        with torch.no_grad():
            xs = rate_encode(test_X.to(device), args.T, gain=2.0)
            lg, aux = model(xs[:, 0], hard=True)
            print(f"hard-mode (event-driven) single sample: "
                  f"spike_v={float(aux['spike_v'])} spike_ve={float(aux['spike_ve'])} "
                  f"spike_e={float(aux['spike_e'])} logits={[round(v, 4) for v in lg.tolist()]}")


if __name__ == "__main__":
    main()
