"""Optional training safeguards and learning-rate schedules.

Every option is off by default, so train.py behaves as in the original repository
unless a flag is given:
  --warmup_epochs N      linear warmup from 1% of --lr over N epochs
  --lr_schedule S        cosine (original), poly, step, sgdr, onecycle
  --min_lr X             floor of the schedule (original cosine floor: 1e-7)
  --clip_grad X          clip the global gradient norm to X (0 = off)
  --skip_nonfinite       skip a batch whose loss or gradient norm is NaN/inf
  --amp bf16             bf16 autocast for the forward pass; the loss stays in fp32
  --seed N               seed Python, NumPy and PyTorch
"""
import math
import random

import numpy as np
import torch


def add_training_args(parser):
    g = parser.add_argument_group("training safeguards and schedules (all off by default)")
    g.add_argument("--warmup_epochs", type=int, default=0)
    g.add_argument("--lr_schedule", default="cosine", choices=["cosine", "poly", "step", "sgdr", "onecycle"])
    g.add_argument("--min_lr", type=float, default=1e-7)
    g.add_argument("--sgdr_t0", type=int, default=10, help="first cycle length (epochs) for sgdr")
    g.add_argument("--clip_grad", type=float, default=0.0)
    g.add_argument("--skip_nonfinite", action="store_true")
    g.add_argument("--amp", default="none", choices=["none", "bf16"])
    g.add_argument("--seed", type=int, default=None)
    return parser


def seed_everything(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_scheduler(optim, args, steps_per_epoch):
    """Return (scheduler, per_batch). With the defaults this is the original CosineAnnealingLR."""
    E, W = args.epoch, args.warmup_epochs
    S = torch.optim.lr_scheduler
    if args.lr_schedule == "cosine" and W == 0:
        return S.CosineAnnealingLR(optim, E, eta_min=args.min_lr), False
    if args.lr_schedule == "onecycle":
        return S.OneCycleLR(optim, max_lr=args.lr, total_steps=E * steps_per_epoch,
                            pct_start=max(W, 1) / E, final_div_factor=args.lr / max(args.min_lr, 1e-12) / 25), True
    floor = args.min_lr / args.lr

    def factor(ep):  # ep counts from 0
        if ep < W:
            return 0.01 + 0.99 * (ep + 1) / W
        t = min(1.0, (ep - W) / max(E - W - 1, 1))
        if args.lr_schedule == "cosine":
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
        if args.lr_schedule == "poly":
            return floor + (1 - floor) * (1 - t) ** 0.9
        if args.lr_schedule == "step":
            return 1.0 if t < 0.6 else (0.1 if t < 0.85 else 0.01)
        T, e = args.sgdr_t0, ep - W  # sgdr: cosine cycles of length T0, 2*T0, ...
        while e >= T:
            e -= T
            T *= 2
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * e / T))

    return S.LambdaLR(optim, factor), False


def autocast(args):
    if args.amp == "bf16":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cuda", enabled=False)


def backward_and_step(loss, model, optim, args):
    """Backward, optional clipping, step. Returns False when the batch was skipped."""
    if args.skip_nonfinite and not torch.isfinite(loss):
        optim.zero_grad(set_to_none=True)
        return False
    loss.backward()
    if args.clip_grad > 0:
        norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.clip_grad)
        if args.skip_nonfinite and not torch.isfinite(norm):
            optim.zero_grad(set_to_none=True)
            return False
    optim.step()
    return True
