import gzip
import math
import os
import shutil
import urllib.request

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

RUNS_DIR = "../modified_snn"
OUT_FILE = "training_dynamics_results.pt"
MNIST_PATH = "/tmp/data/mnist"
SHD_ROOT = os.path.expanduser("~/data/hdspikes")

SEEDS = [6, 12, 18, 24, 30]
N_TEST = 512
BATCH = 128
GRADIENT_BATCH = {"rate_mnist": 128, "shd": 64, "randman": 128}
N_HESSIAN_CHECKPOINTS = 5
N_DIRECTIONS = 20
DIRECTION_SEED = 0
TAU_MEM = 10.0
THRESHOLD = 1.0
SUPERSPIKE_BETA = 10.0
DATASETS = {
    "rate_mnist": dict(dts=(1, 0.1), T=100),
    "shd": dict(dts=(10, 1), T=1000),
    "randman": dict(dts=(1, 0.1), T=100),
}
PARAM_NAMES = ["fc1.weight", "fc1_rec.weight", "fc2.weight", "b1", "b2"]

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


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


def rate_mnist_batches(dt, T, ck=None):
    test = datasets.MNIST(MNIST_PATH, train=False, download=True, transform=transforms.ToTensor())
    idx = torch.randperm(len(test), generator=torch.Generator().manual_seed(1234))[:N_TEST]
    images = torch.stack([test[i][0].view(-1) for i in idx.tolist()])
    labels = torch.tensor([test[i][1] for i in idx.tolist()])
    n = int(round(T / dt))
    out = []
    for b in range(N_TEST // BATCH):
        sl = slice(b * BATCH, (b + 1) * BATCH)
        p = (images[sl] * 50 * dt * 1e-3).clamp(0, 1).unsqueeze(0).expand(n, -1, -1).contiguous()
        x = torch.bernoulli(p, generator=torch.Generator().manual_seed(1234 + 1000 * b))
        out.append((x.bool(), labels[sl]))
    return out


BATCHES = {"rate_mnist": rate_mnist_batches, "shd": shd_batches, "randman": randman_batches}


class ATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (1 + (math.pi * x).pow(2))


class SuperSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (SUPERSPIKE_BETA * x.abs() + 1.0).pow(2)


def forward(P, x, dt, spike, spiking_readout):
    beta = math.exp(-dt / TAU_MEM)
    scale = 1.0 - beta
    K, B, _ = x.shape
    H, O = P["fc1.weight"].shape[0], P["fc2.weight"].shape[0]
    V1 = x.new_zeros(B, H)
    V2 = x.new_zeros(B, O)
    S_prev = x.new_zeros(B, H)
    W_rec = P.get("fc1_rec.weight")
    S1_rec, U2_rec = [], []
    for k in range(K):
        bias_on = 0.0 if k == 0 else 1.0
        I1 = x[k] @ P["fc1.weight"].T + bias_on * scale * P["b1"]
        if W_rec is not None:
            I1 = I1 + S_prev @ W_rec.T
        U1 = beta * V1 + I1
        S1 = spike(U1 - THRESHOLD)
        V1 = U1 * (1 - S1.detach())
        U2 = beta * V2 + S1 @ P["fc2.weight"].T + bias_on * scale * P["b2"]
        if spiking_readout:
            S2 = spike(U2 - THRESHOLD)
            V2 = U2 * (1 - S2.detach())
        else:
            V2 = U2
        S_prev = S1
        S1_rec.append(S1)
        U2_rec.append(U2)
    return torch.stack(S1_rec), torch.stack(U2_rec)


def per_step_loss(U2, y):
    return sum(F.cross_entropy(U2[k], y) for k in range(U2.shape[0]))


def to_params(sd, requires_grad=False, dev=None, dtype=torch.float32):
    dev = device if dev is None else dev
    return {n: sd[n].to(dtype).to(dev).clone().requires_grad_(requires_grad)
            for n in PARAM_NAMES if n in sd}


def norm(tensors):
    return math.sqrt(sum((t.detach().cpu().double() ** 2).sum().item() for t in tensors if t is not None))


@torch.no_grad()
def test_checkpoint(sd, batches, dt, net):
    P = to_params(sd)
    losses, correct, total, rates = [], 0, 0, []
    for x, y in batches:
        x, y = x.to(device).float(), y.to(device)
        S1, U2 = forward(P, x, dt, *net)
        losses.append(per_step_loss(U2, y).item())
        correct += (U2.sum(0).argmax(1) == y).sum().item()
        total += len(y)
        rates.append(S1.mean((0, 1)).cpu().numpy())
    return float(np.mean(losses)), 100.0 * correct / total, np.mean(rates, 0) * 1000.0 / dt


def gradient_norm(sd, batch, dt, net, dev=None, dtype=torch.float32):
    P = to_params(sd, True, dev, dtype)
    x, y = batch[0].to(P["b1"].device).to(dtype), batch[1].to(P["b1"].device)
    loss = per_step_loss(forward(P, x, dt, *net)[1], y)
    g = norm(torch.autograd.grad(loss, list(P.values())))
    if not np.isfinite(g) and dtype == torch.float32:
        return gradient_norm(sd, batch, dt, net, torch.device("cpu"), torch.float64)
    return g


def hessian_vector_norms(sd, batch, dt, net, direction_seed, dev=None, dtype=torch.float32):
    P = to_params(sd, True, dev, dtype)
    params = list(P.values())
    x, y = batch[0].to(params[0].device).to(dtype), batch[1].to(params[0].device)
    loss = per_step_loss(forward(P, x, dt, *net)[1], y)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    g = norm(grads)
    gen = torch.Generator().manual_seed(direction_seed)
    Hv_norms = []
    for i in range(N_DIRECTIONS):
        v = [torch.randn(p.shape, generator=gen) for p in params]
        v_norm = torch.sqrt(sum((t ** 2).sum() for t in v))
        v = [(t / v_norm).to(params[0].device).to(dtype) for t in v]
        Hv = torch.autograd.grad(grads, params, grad_outputs=v,
                                 retain_graph=(i < N_DIRECTIONS - 1), allow_unused=True)
        Hv_norms.append(norm(Hv))
    Hv_norms = np.array(Hv_norms)
    if not (np.isfinite(g) and np.all(np.isfinite(Hv_norms))) and dtype == torch.float32:
        return hessian_vector_norms(sd, batch, dt, net, direction_seed, torch.device("cpu"), torch.float64)
    return g, Hv_norms


def hessian_checkpoints(n):
    first = 1 if n > 1 else 0
    k = min(N_HESSIAN_CHECKPOINTS, n - first)
    return sorted(set(np.linspace(first, n - 1, k).round().astype(int).tolist()))


results = torch.load(OUT_FILE, weights_only=False) if os.path.exists(OUT_FILE) else {}
for dataset, cfg in DATASETS.items():
    for dt in cfg["dts"]:
        batches = BATCHES[dataset](dt, cfg["T"])
        nb = GRADIENT_BATCH[dataset]
        fixed_batch = (batches[0][0][:, :nb], batches[0][1][:nb])
        for arch in ("ff", "rec"):
            nonspiking = dataset == "randman" and arch == "rec"
            net = (SuperSpike.apply if nonspiking else ATan.apply, not nonspiking)
            for seed in SEEDS:
                key = (dataset, arch, dt, seed)
                if key in results:
                    continue
                run = torch.load(run_path(dataset, arch, dt, seed), map_location="cpu", weights_only=False)
                checkpoints = run["checkpoints"]
                iterations = sorted(checkpoints)

                tests = [test_checkpoint(checkpoints[it], batches, dt, net) for it in iterations]
                grad_norms = [gradient_norm(checkpoints[it], fixed_batch, dt, net) for it in iterations]
                picks = hessian_checkpoints(len(iterations))
                hessians = [hessian_vector_norms(checkpoints[iterations[i]], fixed_batch, dt, net,
                                                 DIRECTION_SEED + 1000 * j) for j, i in enumerate(picks)]

                results[key] = dict(
                    iterations=np.array(iterations),
                    test_loss=np.array([t[0] for t in tests]),
                    test_accuracy=np.array([t[1] for t in tests]),
                    hidden_rate_hz=np.stack([t[2] for t in tests]),
                    gradient_norm=np.array(grad_norms),
                    hessian_iterations=np.array([iterations[i] for i in picks]),
                    hessian_gradient_norm=np.array([h[0] for h in hessians]),
                    hessian_vector_norms=np.stack([h[1] for h in hessians]),
                )
                torch.save(results, OUT_FILE)
                ratio = results[key]["hessian_vector_norms"] / results[key]["hessian_gradient_norm"][:, None]
                print(f"{dataset} {arch} dt {dt} seed {seed}: final test loss {tests[-1][0]:.2f}, "
                      f"accuracy {tests[-1][1]:.1f}%, hidden rate {tests[-1][2].mean():.1f} Hz, "
                      f"gradient norm {grad_norms[-1]:.3g}, ||Hv|| / ||g|| "
                      + " ".join(f"{np.exp(np.log(row).mean()):.2e}" for row in ratio))
