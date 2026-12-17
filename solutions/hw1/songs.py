"""Year prediction using only the CSVs from songs_prediction_2026."""
import argparse
import copy
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from optimizers import AdamW

FEATURES = [str(i) for i in range(90)]
SEED = 2026
EPOCHS = 35
BATCH = 256
RESULTS = Path("results")


def read_data(path):
    # Both training files contain the original (unnamed) pandas row index.
    with ZipFile(path) as archive:
        x = pd.read_csv(archive.open("train_x.csv"), index_col=0)
        y = pd.read_csv(archive.open("train_y.csv"), index_col=0)
        test = pd.read_csv(archive.open("test_x.csv"), index_col="id")
    if set(x) != set(FEATURES) or set(test) != set(FEATURES) or list(y) != ["year"]:
        raise ValueError("Unexpected columns for songs_prediction_2026")
    if not all(df.index.is_unique and not df.index.hasnans for df in (x, y, test)):
        raise ValueError("Missing or repeated identifier")
    if not x.index.sort_values().equals(y.index.sort_values()):
        raise ValueError("Training IDs do not match")
    if len(x) != 14000 or len(test) != 6000:
        raise ValueError("Wrong number of rows for the 2026 competition")
    train_x = torch.tensor(x[FEATURES].values, dtype=torch.float32)
    train_y = torch.tensor(y.loc[x.index, "year"].values, dtype=torch.float32)
    test_x = torch.tensor(test[FEATURES].values, dtype=torch.float32)
    if not all(torch.isfinite(a).all() for a in (train_x, train_y, test_x)):
        raise ValueError("Found non-finite values")
    return train_x, train_y, test_x, test.index


class YearNet(nn.Module):
    """The auxiliary decade head regularizes the shared representation."""
    def __init__(self, x, y):
        super().__init__()
        scale, center = torch.std_mean(x, dim=0, unbiased=False)
        self.register_buffer("center", center)
        self.register_buffer("scale", scale.clamp_min(1e-6))
        self.register_buffer("year_center", y.mean())
        self.register_buffer("year_scale", y.std(unbiased=False).clamp_min(1.))
        # Features with very long tails are compressed before the first layer.
        self.body = nn.Sequential(
            nn.Linear(len(FEATURES), 256, bias=False), nn.BatchNorm1d(256),
            nn.SiLU(), nn.Dropout(0.35),
            nn.Linear(256, 128, bias=False), nn.BatchNorm1d(128),
            nn.SiLU(), nn.Dropout(0.30),
            nn.Linear(128, 64), nn.SiLU(),
        )
        self.year = nn.Linear(64, 1)
        self.decade = nn.Linear(64, 10)  # 1920s to 2010s

    def forward(self, x):
        h = self.body(torch.asinh((x - self.center) / self.scale))
        return self.year(h).squeeze(1), self.decade(h)

    def loss(self, x, y):
        z, logits = self(x)
        target = (y - self.year_center) / self.year_scale
        decade = (y.long() - 1920) // 10
        return F.mse_loss(z, target) + 0.15 * F.cross_entropy(logits, decade)

    @torch.no_grad()
    def predict(self, x):
        self.eval()
        z, _ = self(x)
        return (z * self.year_scale + self.year_center).clamp(1922, 2011).round().long()


def mse(pred, target):
    return (pred - target).square().mean().item()


def fit(x, y, method, epochs, validation=None):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED + 1)
    net = YearNet(x, y)
    if method == "SGD":
        opt = torch.optim.SGD(net.parameters(), lr=0.02, momentum=0.9)
    else:
        cls = {"AdamW": AdamW, "torch.AdamW": torch.optim.AdamW}[method]
        opt = cls(net.parameters(), lr=0.002, weight_decay=0.02)

    history = []
    best_score = float("inf")
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(x), generator=gen).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = net.loss(x[ids], y[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError((method, epoch))
            loss.backward()
            opt.step()
        if validation is not None:
            vx, vy = validation
            score = mse(net.predict(vx), vy)
            history.append(dict(method=method, epoch=epoch, train_mse=mse(net.predict(x), y),
                                val_mse=score))
            if score < best_score:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(net.state_dict())
    if validation is None:
        return net
    net.load_state_dict(best_state)
    return net, best_epoch, best_score, history


def submission(ids, prediction):
    # Kaggle Overview explicitly requests "index,year"; test_x calls this field id.
    if len(ids) != len(prediction) or not ids.is_unique or ids.hasnans:
        raise ValueError("Invalid submission identifiers")
    if prediction.ndim != 1 or prediction.dtype != torch.long:
        raise ValueError("Expect one integer year per song")
    if not ((prediction >= 1922) & (prediction <= 2011)).all():
        raise ValueError("Year outside competition range")
    return pd.DataFrame({"index": ids.to_numpy(), "year": prediction.tolist()})


def run(archive, output):
    torch.set_num_threads(4)
    x, y, test, ids = read_data(archive)
    permutation = torch.randperm(len(y), generator=torch.Generator().manual_seed(SEED))
    train, val, hold = permutation.split([11200, 1400, 1400])
    constant = y[train].mean().round()
    scores = [dict(method="Mean", epoch=0, val_mse=mse(constant, y[val]),
                   holdout_mse=mse(constant, y[hold]))]
    histories = []
    checkpoints = {}
    for method in ("SGD", "torch.AdamW", "AdamW"):
        model, epoch, best, log = fit(x[train], y[train], method, EPOCHS, (x[val], y[val]))
        histories.extend(log)
        checkpoints[method] = epoch
        scores.append(dict(method=method, epoch=epoch, val_mse=best,
                           holdout_mse=mse(model.predict(x[hold]), y[hold])))
        print(scores[-1], flush=True)

    # Refit a single model with the custom optimizer. No blending or test-time tuning.
    model = fit(x, y, "AdamW", checkpoints["AdamW"])
    result = submission(ids, model.predict(test))
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(scores).to_csv(RESULTS / "songs_scores.csv", index=False)
    pd.DataFrame(histories).to_csv(RESULTS / "songs_curves.csv", index=False)
    result.to_csv(output, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path, help="Original songs-prediction-2026.zip")
    parser.add_argument("--out", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()
    run(args.archive, args.out)
