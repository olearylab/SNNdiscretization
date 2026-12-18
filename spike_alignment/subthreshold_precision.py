import gzip
import os
import shutil
import urllib.request

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

RUNS_DIR = "../modified_snn"
OUT_FILE = "subthreshold_precision_results.pt"
MNIST_PATH = "/tmp/data/mnist"
SHD_ROOT = os.path.expanduser("~/data/hdspikes")

SEEDS = [6, 12, 18, 24, 30]
N_TEST = 256
BATCH = 128
TAU_MEM = 10.0
THRESHOLD = 1.0
DATASETS = {
    "rate_mnist": dict(dts=(1, 0.1), T=100),
    "shd": dict(dts=(10, 1), T=1000),
    "randman": dict(dts=(1, 0.1), T=100),
}
F64 = torch.float64
torch.set_grad_enabled(False)


def run_path(dataset, arch, dt, seed):
    return os.path.join(RUNS_DIR, dataset, f"{dataset}_{arch}_modified_dt_{dt}_seed_{seed}.pt")


class SHDDataset(Dataset):
    def __init__(self, h5_path):
        self.f = h5py.File(h5_path, "r")
        self.times = self.f["spikes"]["times"]
        self.units = self.f["spikes"]["units"]
        self.labels = np.array(self.f["labels"], dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (np.array(self.times[idx], dtype=np.float64),
                np.array(self.units[idx], dtype=np.int64), int(self.labels[idx]))


def shd_test_path():
    h5_path = os.path.join(SHD_ROOT, "shd_test.h5")
    if not os.path.exists(h5_path):
        os.makedirs(SHD_ROOT, exist_ok=True)
        urllib.request.urlretrieve("https://zenkelab.org/datasets/shd_test.h5.gz", h5_path + ".gz")
        with gzip.open(h5_path + ".gz", "rb") as f_in, open(h5_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(h5_path + ".gz")
    return h5_path


def shd_batches(dt, T, ck=None):
    N, dt_s = int(round(T / dt)), dt * 1e-3

    def collate(batch):
        x = torch.zeros(N, len(batch), 700)
        y = torch.zeros(len(batch), dtype=torch.long)
        for i, (times, units, label) in enumerate(batch):
            b = (times / dt_s).astype(np.int64)
            m = (b >= 0) & (b < N) & (units >= 0) & (units < 700)
            x[b[m], i, units[m]] = 1.0
            y[i] = label
        return x, y

    out = []
    for x, y in DataLoader(SHDDataset(shd_test_path()), batch_size=BATCH, shuffle=False,
                           drop_last=True, collate_fn=collate):
        out.append((x.bool(), y))
        if len(out) * BATCH >= N_TEST:
            break
    return out


def randman_test_times():
    nb_classes, nb_units, f_cutoff, data_seed, tau_randman = 10, 20, 1000, 0, 50.0
    ks = torch.arange(1, f_cutoff + 1, dtype=torch.float32)
    all_times, all_labels = [], []
    for c in range(nb_classes):
        params = torch.rand(nb_units, 1, 3, f_cutoff,
                            generator=torch.Generator().manual_seed(data_seed + c))
        x = torch.rand(1000, 1, generator=torch.Generator().manual_seed(1000 + c))
        A, B, C = (params[:, 0, i, :].unsqueeze(0) for i in range(3))
        phase = 2 * np.pi * (ks.view(1, 1, -1) * B * x[:, 0].view(-1, 1, 1) + C)
        out = torch.ones(1000, nb_units) * ((1.0 / ks).view(1, 1, -1) * A * torch.sin(phase)).sum(-1)
        mn, mx = out.min(0, keepdim=True).values, out.max(0, keepdim=True).values
        all_times.append((((out - mn) / (mx - mn + 1e-9)) * tau_randman).numpy())
        all_labels.append(np.full(1000, c, dtype=np.int64))
    times, labels = np.concatenate(all_times), np.concatenate(all_labels)
    perm = np.random.default_rng(data_seed).permutation(len(labels))
    n_train = int(0.8 * len(labels))
    return times[perm][n_train:], labels[perm][n_train:]


def randman_batches(dt, T, ck=None):
    times, labels = randman_test_times()
    N = int(round(T / dt))
    out = []
    for i0 in range(0, N_TEST, BATCH):
        x = torch.zeros(N, BATCH, 20)
        for i in range(BATCH):
            b = np.floor(times[i0 + i] / dt).astype(np.int64)
            v = (b >= 0) & (b < N)
            x[b[v], i, np.arange(20)[v]] = 1.0
        out.append((x.bool(), torch.from_numpy(labels[i0:i0 + BATCH])))
    return out


def rate_mnist_batches(dt, T, ck):
    transform = transforms.Compose([
        transforms.Resize((28, 28)), transforms.Grayscale(),
        transforms.ToTensor(), transforms.Normalize((0,), (1,))])
    test = datasets.MNIST(MNIST_PATH, train=False, download=True, transform=transform)
    g = torch.Generator().manual_seed(ck)
    perm = torch.randperm(len(test), generator=g)[:2048]
    loader = DataLoader(Subset(test, perm.tolist()), batch_size=BATCH, shuffle=False, drop_last=True)
    n, gain = int(round(T / dt)), 50 * dt * 0.001
    torch.manual_seed(1234)
    out = []
    for x, y in loader:
        p = x.repeat(tuple([n] + [1] * x.dim())) * gain
        out.append((torch.bernoulli(torch.clamp(p, 0, 1)).view(n, x.shape[0], -1).bool(), y))
        if len(out) * BATCH >= N_TEST:
            break
    return out


BATCHES = {"rate_mnist": rate_mnist_batches, "shd": shd_batches, "randman": randman_batches}


def regrid_up(x, k):
    out = torch.zeros((x.shape[0] * k,) + tuple(x.shape[1:]), dtype=x.dtype)
    out[::k] = x
    return out


def hidden_layer(p, x, dt):
    K, B = x.shape[0], x.shape[1]
    H = p["W1"].shape[0]
    beta = float(np.exp(-dt / TAU_MEM))
    bias = (1.0 - beta) * p["b1"]
    U = torch.zeros(B, H, dtype=F64)
    S_prev = torch.zeros(B, H, dtype=F64)
    U_rec = torch.zeros(K, B, H, dtype=F64)
    S_rec = torch.zeros(K, B, H, dtype=F64)
    ff = x.to(F64).reshape(K, B, -1) @ p["W1"].T
    for k in range(K):
        cur = ff[k] + (0.0 if k == 0 else 1.0) * bias
        if p["Wr"] is not None:
            cur = cur + S_prev @ p["Wr"].T
        U = beta * U + cur
        U_rec[k] = U
        s = (U > THRESHOLD).to(F64)
        U = U * (1.0 - s)
        S_rec[k] = s
        S_prev = s
    return U_rec, S_rec


def first_spike_step(S, default):
    mask = S.sum(2) > 0
    N = mask.shape[0]
    idx = torch.arange(N).unsqueeze(1).expand_as(mask)
    first = torch.where(mask, idx, torch.full_like(idx, N + 10)).min(0).values
    return torch.where(first > N, torch.full_like(first, default), first)


results = {}
for dataset, cfg in DATASETS.items():
    dt_c, dt_f = cfg["dts"]
    k = int(round(dt_c / dt_f))
    Nc = int(round(cfg["T"] / dt_c))
    inputs = {}
    for arch in ("ff", "rec"):
        for seed in SEEDS:
            run = torch.load(run_path(dataset, arch, dt_c, seed), map_location="cpu", weights_only=False)
            ck = max(run["checkpoints"].keys())
            sd = run["checkpoints"][ck]
            p = {"W1": sd["fc1.weight"].to(F64), "b1": sd["b1"].to(F64),
                 "Wr": sd["fc1_rec.weight"].to(F64) if arch == "rec" else None}
            key = ck if dataset == "rate_mnist" else None
            if key not in inputs:
                inputs[key] = [x.float() for x, _ in BATCHES[dataset](dt_c, cfg["T"], ck)]
            subthreshold = p["b1"] <= THRESHOLD

            rel_all, diff_all = [], []
            for x_c in inputs[key]:
                U_c, S_c = hidden_layer(p, x_c, dt_c)
                U_f, S_f = hidden_layer(p, regrid_up(x_c, k), dt_f)
                diff = (U_f[::k] - U_c).abs()[:, :, subthreshold].amax(dim=2)
                first = torch.minimum(first_spike_step(S_c, Nc - 1),
                                      first_spike_step(S_f, Nc * k - 1) // k)
                rel = torch.arange(Nc).unsqueeze(1) - first.unsqueeze(0)
                rel_all.append(rel.numpy().ravel())
                diff_all.append(diff.numpy().ravel())
            rel, diff = np.concatenate(rel_all), np.concatenate(diff_all)
            steps = np.arange(rel.min(), rel.max() + 1)
            res = dict(
                time_from_first_spike_ms=steps * dt_c,
                median_abs_dU=np.array([np.median(diff[rel == s]) for s in steps]),
                max_abs_dU_before_first_spike=float(diff[rel <= 0].max()),
                max_abs_dU_after_first_spike=float(diff[rel >= 1].max()) if (rel >= 1).any() else float("nan"),
            )
            results[(dataset, arch, seed)] = res
            print(f"{dataset} {arch} seed {seed}: max |dU| before first hidden spike "
                  f"{res['max_abs_dU_before_first_spike']:.1e}, after "
                  f"{res['max_abs_dU_after_first_spike']:.1e}")
            torch.save(results, OUT_FILE)
