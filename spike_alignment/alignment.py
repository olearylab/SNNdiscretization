import gzip
import os
import shutil
import urllib.request

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

INPUT = "padded"
RUNS_DIR = "../modified_snn"
OUT_FILE = "alignment_results.pt"
MNIST_PATH = "/tmp/data/mnist"
SHD_ROOT = os.path.expanduser("~/data/hdspikes")

SEEDS = [6, 12, 18, 24, 30]
N_TEST = 512
BATCH = 128
TAU_MEM = 10.0
TAU_VR = 5.0
THRESHOLD = 1.0
DATASETS = {
    "rate_mnist": dict(dts=(1, 0.1), T=100),
    "shd": dict(dts=(10, 1), T=1000),
    "randman": dict(dts=(1, 0.1), T=100),
}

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


def load_params(path):
    run = torch.load(path, map_location="cpu", weights_only=False)
    ck = max(run["checkpoints"].keys())
    sd = run["checkpoints"][ck]
    p = {"W1": sd["fc1.weight"], "W2": sd["fc2.weight"], "b1": sd["b1"], "b2": sd["b2"],
         "Wr": sd.get("fc1_rec.weight")}
    return {k: (v.float().to(device) if v is not None else None) for k, v in p.items()}, ck


def input_current(x, W1, chunk=100):
    out = torch.empty(x.shape[0], x.shape[1], W1.shape[0], device=device)
    for k0 in range(0, x.shape[0], chunk):
        out[k0:k0 + chunk] = x[k0:k0 + chunk].to(device).float() @ W1.T
    return out


@torch.no_grad()
def run_net(p, ff, dt, spiking_readout):
    K, B, H = ff.shape
    O = p["W2"].shape[0]
    beta = float(np.exp(-dt / TAU_MEM))
    bias1, bias2 = (1 - beta) * p["b1"], (1 - beta) * p["b2"]
    U1 = torch.zeros(B, H, device=device)
    U2 = torch.zeros(B, O, device=device)
    S_prev = torch.zeros(B, H, device=device)
    S = torch.zeros(K, B, H, dtype=torch.bool, device=device)
    M = torch.zeros(K, B, O, device=device)
    for k in range(K):
        on = 0.0 if k == 0 else 1.0
        cur = ff[k] + on * bias1
        if p["Wr"] is not None:
            cur = cur + S_prev @ p["Wr"].T
        U1 = beta * U1 + cur
        s = U1 > THRESHOLD
        U1 = U1 * (~s)
        S[k] = s
        S_prev = s.float()
        U2 = beta * U2 + S_prev @ p["W2"].T + on * bias2
        M[k] = U2
        if spiking_readout:
            U2 = U2 * (~(U2 > THRESHOLD))
    return S, M


@torch.no_grad()
def van_rossum_distance(S_a, S_b, r, dt_fine):
    B, C = S_b.shape[1], S_b.shape[2]
    a = float(np.exp(-dt_fine / TAU_VR))
    f1 = torch.zeros(B, C, device=device)
    f2 = torch.zeros(B, C, device=device)
    num = torch.zeros(B, device=device)
    den = torch.zeros(B, device=device)
    for j in range(S_b.shape[0]):
        f1 = a * f1
        if j % r == 0:
            f1 = f1 + S_a[j // r].to(device).float()
        f2 = a * f2 + S_b[j].to(device).float()
        num += ((f1 - f2) ** 2).sum(1)
        den += (f1 ** 2 + f2 ** 2).sum(1)
    return torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num)).cpu().numpy()


def membrane_distance(M_c, M_f, r):
    Mf = M_f[::r]
    num = ((M_c - Mf) ** 2).sum((0, 2))
    den = (M_c ** 2 + Mf ** 2).sum((0, 2))
    return torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num)).cpu().numpy()


def match_spikes(S_a, dt_a, S_b, dt_b, tol):
    B, H = S_a.shape[1], S_a.shape[2]
    ia = torch.nonzero(S_a.permute(1, 2, 0)).cpu().numpy()
    ib = torch.nonzero(S_b.permute(1, 2, 0)).cpu().numpy()
    key_a, t_a = ia[:, 0] * H + ia[:, 1], ia[:, 2] * dt_a
    key_b, t_b = ib[:, 0] * H + ib[:, 1], ib[:, 2] * dt_b
    keys = np.arange(B * H)
    a0, a1 = np.searchsorted(key_a, keys), np.searchsorted(key_a, keys, side="right")
    b0, b1 = np.searchsorted(key_b, keys), np.searchsorted(key_b, keys, side="right")
    eps = 1e-9 * tol
    matched = 0
    for key in np.nonzero((a1 > a0) & (b1 > b0))[0]:
        ta = t_a[a0[key]:a1[key]].tolist()
        tb = t_b[b0[key]:b1[key]].tolist()
        candidates = []
        j0, nb = 0, len(tb)
        for i, t in enumerate(ta):
            while j0 < nb and tb[j0] < t - tol - eps:
                j0 += 1
            j = j0
            while j < nb and tb[j] <= t + tol + eps:
                candidates.append((abs(tb[j] - t), i, j))
                j += 1
        candidates.sort()
        used_a, used_b = set(), set()
        for _, i, j in candidates:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            matched += 1
    return np.array([matched, len(t_a), len(t_b)], dtype=float)


results = {}
for dataset, cfg in DATASETS.items():
    dt_c, dt_f = cfg["dts"]
    r = int(round(dt_c / dt_f))
    inputs = {}
    for arch in ("ff", "rec"):
        spiking_readout = not (dataset == "randman" and arch == "rec")
        for seed in SEEDS:
            p, ck = load_params(run_path(dataset, arch, dt_c, seed))
            key = ck if dataset == "rate_mnist" else None
            if key not in inputs:
                coarse = BATCHES[dataset](dt_c, cfg["T"], ck)
                if INPUT == "padded":
                    fine = [(regrid_up(x, r), y) for x, y in coarse]
                else:
                    fine = BATCHES[dataset](dt_f, cfg["T"], ck)
                inputs[key] = list(zip(coarse, fine))

            D_hidden, D_hidden_ref, D_out, D_out_ref = [], [], [], []
            changed, acc_c, acc_f, rate_c, rate_f = [], [], [], [], []
            counts, counts_ref = np.zeros(3), np.zeros(3)
            for (x_c, y), (x_f, _) in inputs[key]:
                y = y.to(device)
                S_c, M_c = run_net(p, input_current(x_c, p["W1"]), dt_c, spiking_readout)
                S_f, M_f = run_net(p, input_current(x_f, p["W1"]), dt_f, spiking_readout)
                S_other, M_other = torch.roll(S_c, 1, dims=1), torch.roll(M_c, 1, dims=1)

                D_hidden.append(van_rossum_distance(S_c, S_f, r, dt_f))
                D_hidden_ref.append(van_rossum_distance(S_c, S_other, 1, dt_c))
                D_out.append(membrane_distance(M_c, M_f, r))
                D_out_ref.append(membrane_distance(M_c, M_other, 1))
                counts += match_spikes(S_c, dt_c, S_f, dt_f, dt_c)
                counts_ref += match_spikes(S_c, dt_c, S_other, dt_c, dt_c)

                pred_c, pred_f = M_c.sum(0).argmax(1), M_f.sum(0).argmax(1)
                changed.append((pred_c != pred_f).float().cpu().numpy())
                acc_c.append((pred_c == y).float().cpu().numpy())
                acc_f.append((pred_f == y).float().cpu().numpy())
                rate_c.append(S_c.float().mean().item() * 1000 / dt_c)
                rate_f.append(S_f.float().mean().item() * 1000 / dt_f)

            res = dict(
                van_rossum_hidden=float(np.concatenate(D_hidden).mean()),
                van_rossum_hidden_different_sample=float(np.concatenate(D_hidden_ref).mean()),
                output_membrane_distance=float(np.concatenate(D_out).mean()),
                output_membrane_distance_different_sample=float(np.concatenate(D_out_ref).mean()),
                coarse_spikes_reproduced=float(counts[0] / max(counts[1], 1) * 100),
                coarse_spikes_reproduced_different_sample=float(counts_ref[0] / max(counts_ref[1], 1) * 100),
                spike_count_ratio=float(counts[2] / max(counts[1], 1)),
                changed_prediction=float(np.concatenate(changed).mean() * 100),
                accuracy_coarse=float(np.concatenate(acc_c).mean() * 100),
                accuracy_fine=float(np.concatenate(acc_f).mean() * 100),
                hidden_rate_coarse_hz=float(np.mean(rate_c)),
                hidden_rate_fine_hz=float(np.mean(rate_f)),
            )
            results[(dataset, arch, seed)] = res
            print(f"{dataset} {arch} seed {seed}: " + ", ".join(f"{k} {v:.3f}" for k, v in res.items()))
            torch.save(results, OUT_FILE)

print("mean +- SEM over seeds")
for dataset in DATASETS:
    for arch in ("ff", "rec"):
        rows = [results[(dataset, arch, seed)] for seed in SEEDS]
        print(f"{dataset} {arch}")
        for k in rows[0]:
            v = np.array([row[k] for row in rows])
            sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            print(f"    {k}: {v.mean():.3f} +- {sem:.3f}")
