"""Tasks 1 and 3. Run from this directory. All experiments use the same split."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import FashionMNIST

SEED = 2026
BATCH = 512
OUT = Path("results")
ACTIVATIONS = {"ReLU": nn.ReLU, "Tanh": nn.Tanh, "Identity": nn.Identity,
               "LeakyReLU": lambda: nn.LeakyReLU(0.15)}
INITS = ("Constant", "Normal", "Xavier", "He")


class FashionData(FashionMNIST):
    # The original S3 mirror is HTTP only. Keep torchvision's checksum validation.
    mirrors = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"]

    @property
    def raw_folder(self):
        return str(Path(self.root) / "FashionMNIST" / "raw")


def data(root):
    train = FashionData(root, train=True, download=True)
    test = FashionData(root, train=False, download=True)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED))
    x = train.data[order].float().div_(255)
    y = train.targets[order]
    std, mean = torch.std_mean(x[:54000], unbiased=False)
    x.sub_(mean).div_(std)
    xt = (test.data.float() / 255 - mean) / std
    return (x[:54000], y[:54000]), (x[54000:], y[54000:]), (xt, test.targets)


class BaseNetwork(nn.Module):
    def __init__(self, activation, init):
        super().__init__()
        widths = (784, 512, 256, 256, 128, 10)
        self.layers = nn.ModuleList()
        for i, (din, dout) in enumerate(zip(widths, widths[1:])):
            layer = nn.Linear(din, dout)
            if init == "Constant":
                nn.init.constant_(layer.weight, 0.001)
            elif init == "Normal":
                nn.init.normal_(layer.weight, std=0.02)
            elif init == "Xavier":
                nn.init.xavier_normal_(layer.weight)
            elif init == "He":
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            else:
                raise ValueError(init)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)
            if i < len(widths) - 2:
                self.layers.append(ACTIVATIONS[activation]())

    def forward(self, x, trace=None):
        x = x.flatten(1)
        for layer in self.layers:
            x = layer(x)
            if trace is not None:
                x.retain_grad()
                trace.append(x)
        return x


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def magnitude_bins(tensor):
    # First bin is exactly zero, then positive magnitudes separated by powers of ten.
    edges = torch.arange(-16., 2.)
    nonzero = tensor[tensor != 0].abs()
    indices = torch.bucketize(nonzero.log10(), edges, right=True)
    return [tensor.numel() - nonzero.numel(), *torch.bincount(indices, minlength=19).tolist()]


def probe(model, train, activation, init, distributions=None):
    trace = []
    x, y = train
    F.cross_entropy(model(x[:BATCH], trace), y[:BATCH]).backward()
    rows = []
    for i, out in enumerate(trace):
        values, grad = out.detach(), out.grad
        if distributions is not None:
            for field, t in (("output", values), ("gradient", grad)):
                counts = magnitude_bins(t)
                distributions.append(dict(activation=activation, init=init, layer=i+1,
                                          field=field, zero=counts[0],
                                          **{f"bin{k}": n for k, n in enumerate(counts[1:])}))
        rows.append(dict(activation=activation, init=init, layer=i+1,
                         module=type(model.layers[i]).__name__,
                         rms=values.square().mean().sqrt().item(),
                         grad_rms=grad.square().mean().sqrt().item(),
                         std=values.std(unbiased=False).item(),
                         grad_std=grad.std(unbiased=False).item(),
                         zeros=(values == 0).float().mean().item()))
    model.zero_grad(set_to_none=True)
    return rows


@torch.no_grad()
def evaluate(model, split):
    model.eval()
    x, y = split
    pred = torch.cat([model(xb) for xb in x.split(1024)])
    return F.cross_entropy(pred, y).item(), (pred.argmax(1) == y).float().mean().item()


def train_model(model, opt, splits, epochs, config, weights=None):
    (x, y), val, _ = splits
    rng = torch.Generator().manual_seed(SEED + 1)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, norms = 0., []
        for batch in torch.randperm(len(y), generator=rng).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            loss.backward()
            # Global L2 norm before updating parameters, without clipping.
            norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters()]))
            if not torch.isfinite(norm):
                raise FloatingPointError((config, epoch))
            norms.append(norm.item())
            opt.step()
            total += loss.item() * len(batch)
        ce, acc = evaluate(model, val)
        history.append(dict(**config, epoch=epoch, train_ce=total / len(y), val_ce=ce,
                            val_acc=acc, grad_norm=sum(norms) / len(norms)))
        if weights is not None and epoch in (1, epochs):
            record_weights(model, weights, config["optimizer"], epoch)
        print(config, epoch, f"CE={ce:.4f} acc={acc:.4f}", flush=True)
    return history


def record_weights(model, rows, name, epoch):
    w = torch.cat([m.weight.detach().flatten() for m in model.layers if isinstance(m, nn.Linear)])
    counts, edges = torch.histogram(w, bins=100, range=(-0.5, 0.5))
    for lo, hi, count in zip(edges, edges[1:], counts):
        rows.append(dict(optimizer=name, epoch=epoch, left=lo.item(), right=hi.item(),
                         count=int(count), total=w.numel(), outside=w.numel()-int(counts.sum())))


def activations(splits, epochs):
    stats, history, distributions = [], [], []
    for act in ACTIVATIONS:
        for init in INITS:
            torch.manual_seed(SEED)
            net = BaseNetwork(act, init)
            stats.extend(probe(net, splits[0], act, init, distributions))
            history.extend(train_model(net, torch.optim.SGD(net.parameters(), lr=0.01),
                                       splits, epochs, dict(activation=act, init=init)))
    write_csv("layers.csv", stats)
    write_csv("sgd.csv", history)
    write_csv("distributions.csv", distributions)


def optimizers(splits, epochs):
    from optimizers import AdamW, Momentum, RMSProp, Adagrad

    history, weights, results = [], [], []
    for cls, lr in [(AdamW, 0.001), (Momentum, 0.01), (RMSProp, 0.0003), (Adagrad, 0.01)]:
        torch.manual_seed(SEED)
        net = BaseNetwork("ReLU", "He")
        name = cls.__name__
        record_weights(net, weights, name, 0)
        config = dict(optimizer=name, lr=lr)
        history.extend(train_model(net, cls(net.parameters(), lr=lr), splits, epochs,
                                   config, weights))
        loss, accuracy = evaluate(net, splits[-1])
        results.append(dict(**config, test_ce=loss, test_acc=accuracy))
    write_csv("optimizers.csv", history)
    write_csv("weights.csv", weights)
    write_csv("test.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--part", choices=["sgd", "optim", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    splits = data(args.data)
    if args.part != "optim":
        activations(splits, args.epochs)
    if args.part != "sgd":
        optimizers(splits, args.epochs)
