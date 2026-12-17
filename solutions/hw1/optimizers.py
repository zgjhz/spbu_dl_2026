"""Dense, real-valued first-order optimizers with PyTorch's state_dict interface."""
import math

import torch
from torch.optim import Optimizer


class DenseOptimizer(Optimizer):
    def __init__(self, params, **defaults):
        super().__init__(params, defaults)
        for group in self.param_groups:
            for key in ("lr", "weight_decay", "eps"):
                if key in group and (not math.isfinite(group[key]) or group[key] < 0):
                    raise ValueError(f"{key} must be finite and nonnegative")
            for key in ("momentum", "alpha"):
                if key in group and not 0 <= group[key] < 1:
                    raise ValueError(f"{key} must be in [0, 1)")
            if "betas" in group:
                b1, b2 = group["betas"]
                if not (0 <= b1 < 1 and 0 <= b2 < 1):
                    raise ValueError("Both betas must be in [0, 1)")

    @torch.no_grad()
    def step(self, closure=None):
        value = None
        if closure is not None:
            with torch.enable_grad():
                value = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.layout != torch.strided or p.is_complex():
                    raise NotImplementedError("Expected dense real gradients")
                self.update(p, p.grad, self.state[p], group)
        return value


class Momentum(DenseOptimizer):
    def __init__(self, params, lr=0.01, momentum=0.9):
        super().__init__(params, lr=lr, momentum=momentum)

    @staticmethod
    def update(p, g, state, group):
        if not state:
            state["v"] = torch.zeros_like(p)
        velocity = state["v"].mul_(group["momentum"]).add_(g)
        p.add_(velocity, alpha=-group["lr"])


class Adagrad(DenseOptimizer):
    def __init__(self, params, lr=0.01, eps=1e-10):
        super().__init__(params, lr=lr, eps=eps)

    @staticmethod
    def update(p, g, state, group):
        if not state:
            state["s"] = torch.zeros_like(p)
        total = state["s"].addcmul_(g, g)
        p.addcdiv_(g, total.sqrt().add_(group["eps"]), value=-group["lr"])


class RMSProp(DenseOptimizer):
    def __init__(self, params, lr=0.001, alpha=0.99, eps=1e-8):
        super().__init__(params, lr=lr, alpha=alpha, eps=eps)

    @staticmethod
    def update(p, g, state, group):
        if not state:
            state["s"] = torch.zeros_like(p)
        decay = group["alpha"]
        avg = state["s"].mul_(decay).addcmul_(g, g, value=1-decay)
        p.addcdiv_(g, avg.sqrt().add_(group["eps"]), value=-group["lr"])


class AdamW(DenseOptimizer):
    def __init__(self, params, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    @staticmethod
    def update(p, g, state, group):
        if not state:
            state.update(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p))
        state["step"] += 1
        t = state["step"]
        b1, b2 = group["betas"]
        lr = group["lr"]
        p.mul_(1 - lr * group["weight_decay"])
        m = state["m"].mul_(b1).add_(g, alpha=1-b1)
        v = state["v"].mul_(b2).addcmul_(g, g, value=1-b2)
        scale = v.sqrt().div_(math.sqrt(1 - b2**t)).add_(group["eps"])
        p.addcdiv_(m, scale, value=-lr / (1 - b1**t))
