import copy
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

NAME = "randman_rec_modified"
OUT_DIR = "."
RUN_TRAINING = True

seeds = [6, 12, 18, 24, 30]
dt_values = [1, 0.1]
eval_dts = [1, 0.1]
T = 100
tau = 10
tau_randman = 50.0
THRESHOLD = 1.0
SUPERSPIKE_BETA = 10.0

nb_classes = 10
nb_units = 20
nb_samples_per_class = 1000
manifold_dim = 1
alpha = 1
f_cutoff = 1000
data_seed = 0

num_inputs, num_hidden, num_outputs = nb_units, 100, nb_classes
batch_size = 128
learning_rate = 0.01
learning_rate_rec = 1e-4
num_epochs = 30

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


class Randman:
    def __init__(self, embedding_dim, manifold_dim, alpha=1, f_cutoff=1000, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.params = torch.rand(embedding_dim, manifold_dim, 3, f_cutoff, generator=g)
        self.embedding_dim = embedding_dim
        self.manifold_dim = manifold_dim
        self.alpha = alpha
        self.f_cutoff = f_cutoff

    def eval(self, x):
        ks = torch.arange(1, self.f_cutoff + 1, dtype=torch.float32)
        inv_k_alpha = 1.0 / ks.pow(self.alpha)
        out = torch.ones(x.shape[0], self.embedding_dim)
        for d in range(self.manifold_dim):
            xd = x[:, d].view(-1, 1, 1)
            A = self.params[:, d, 0, :].unsqueeze(0)
            B = self.params[:, d, 1, :].unsqueeze(0)
            C = self.params[:, d, 2, :].unsqueeze(0)
            phase = 2 * np.pi * (ks.view(1, 1, -1) * B * xd + C)
            out = out * (inv_k_alpha.view(1, 1, -1) * A * torch.sin(phase)).sum(-1)
        mn = out.min(dim=0, keepdim=True).values
        mx = out.max(dim=0, keepdim=True).values
        return (out - mn) / (mx - mn + 1e-9)


def generate_randman_times():
    all_times, all_labels = [], []
    for c in range(nb_classes):
        rm = Randman(nb_units, manifold_dim, alpha=alpha, f_cutoff=f_cutoff, seed=data_seed + c)
        g = torch.Generator().manual_seed(1000 + c)
        x = torch.rand(nb_samples_per_class, manifold_dim, generator=g)
        all_times.append((rm.eval(x) * tau_randman).numpy())
        all_labels.append(np.full(nb_samples_per_class, c, dtype=np.int64))
    times = np.concatenate(all_times, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    perm = np.random.default_rng(data_seed).permutation(len(labels))
    return times[perm], labels[perm]


class RandmanDataset(Dataset):
    def __init__(self, times, labels):
        self.times = times
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.times[idx], int(self.labels[idx])


def make_collate(N, dt_ms):
    unit_idx = np.arange(nb_units)

    def collate(batch):
        spike_data = torch.zeros(N, len(batch), nb_units, dtype=torch.float)
        labels = torch.zeros(len(batch), dtype=torch.long)
        for i, (times, label) in enumerate(batch):
            bin_idx = np.floor(times / dt_ms).astype(np.int64)
            valid = (bin_idx >= 0) & (bin_idx < N)
            spike_data[bin_idx[valid], i, unit_idx[valid]] = 1.0
            labels[i] = label
        return spike_data, labels
    return collate


times, labels = generate_randman_times()
n_train = int(0.8 * len(labels))
train_ds = RandmanDataset(times[:n_train], labels[:n_train])
test_ds = RandmanDataset(times[n_train:], labels[n_train:])


def test_batches(src_dt, ck=None):
    yield from DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=True,
                          collate_fn=make_collate(int(round(T / src_dt)), src_dt))


def regrid(x, dt_from, dt_to):
    if dt_from == dt_to:
        return x
    N, rest = x.shape[0], x.shape[1:]
    if dt_to < dt_from:
        k = int(round(dt_from / dt_to))
        out = torch.zeros((N * k,) + rest, dtype=x.dtype)
        out[::k] = x
        return out
    k = int(round(dt_to / dt_from))
    return x.reshape((N // k, k) + rest).amax(dim=1)


class SuperSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).float()

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output / (SUPERSPIKE_BETA * x.abs() + 1.0) ** 2


spike_fn = SuperSpike.apply


class Net(nn.Module):
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.fc1 = nn.Linear(num_inputs, num_hidden, bias=False)
        self.fc1_rec = nn.Linear(num_hidden, num_hidden, bias=False)
        nn.init.zeros_(self.fc1_rec.weight)
        self.fc2 = nn.Linear(num_hidden, num_outputs, bias=False)
        k1 = 1.0 / math.sqrt(num_inputs)
        k2 = 1.0 / math.sqrt(num_hidden)
        self.b1 = nn.Parameter(torch.empty(num_hidden).uniform_(-k1, k1))
        self.b2 = nn.Parameter(torch.empty(num_outputs).uniform_(-k2, k2))

    def forward(self, x):
        B = x.shape[1]
        mem1 = torch.zeros((B, num_hidden), device=x.device)
        mem2 = torch.zeros((B, num_outputs), device=x.device)
        spk1 = torch.zeros((B, num_hidden), device=x.device)
        spk1_rec, mem2_rec = [], []
        scale = 1.0 - self.beta
        for step in range(x.shape[0]):
            bias_on = 0.0 if step == 0 else 1.0
            cur1 = self.fc1(x[step].view(B, -1)) + bias_on * scale * self.b1
            mem1 = self.beta * mem1 + cur1 + self.fc1_rec(spk1)
            spk1 = spike_fn(mem1 - THRESHOLD)
            mem1 = mem1 * (1 - spk1.detach())
            spk1_rec.append(spk1)
            cur2 = self.fc2(spk1) + bias_on * scale * self.b2
            mem2 = self.beta * mem2 + cur2
            mem2_rec.append(mem2)
        return torch.stack(spk1_rec, dim=0), torch.stack(mem2_rec, dim=0)


def fname(dt, seed):
    return os.path.join(OUT_DIR, f"{NAME}_dt_{dt}_seed_{seed}.pt")


loss = nn.CrossEntropyLoss()

for seed in seeds:
    for dt in dt_values:
        if not RUN_TRAINING:
            continue
        print(f"seed {seed}, dt {dt} ms")
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        num_steps = int(round(T / dt))
        beta = float(np.exp(-dt / tau))
        collate_fn = make_collate(num_steps, dt)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  drop_last=True, collate_fn=collate_fn)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                 drop_last=True, collate_fn=collate_fn)
        if seed == seeds[0] and dt == dt_values[0]:
            sb, _ = next(iter(train_loader))
            print(f"input {tuple(sb.shape)}, spikes per sample {sb.sum(dim=(0, 2)).mean().item():.1f}")

        net = Net(beta).to(device)
        optimizer = torch.optim.Adam([
            {"params": [p for n, p in net.named_parameters() if n != "fc1_rec.weight"],
             "lr": learning_rate},
            {"params": [net.fc1_rec.weight], "lr": learning_rate_rec},
        ], betas=(0.9, 0.999))

        counter = 0
        checkpoints, loss_hist, acc_hist = {}, [], []
        for epoch in range(num_epochs):
            for spike_data, targets in train_loader:
                spike_data = spike_data.to(device)
                targets = targets.to(device)
                net.train()
                spk1_rec, mem2_rec = net(spike_data)
                loss_val = torch.zeros((1), dtype=torch.float, device=device)
                for step in range(num_steps):
                    loss_val += loss(mem2_rec[step], targets)
                optimizer.zero_grad()
                loss_val.backward()
                optimizer.step()

                loss_hist.append(loss_val.item())
                acc = (mem2_rec.sum(dim=0).argmax(1) == targets).float().mean().item() * 100
                acc_hist.append(acc)
                if counter % 100 == 0:
                    checkpoints[counter] = copy.deepcopy(net.state_dict())
                if counter % 10 == 0:
                    print(f"epoch {epoch}, iteration {counter}, train loss {loss_val.item():.2f}, "
                          f"train acc {acc:.2f}%")
                counter += 1

        eval_results = {}
        for it in sorted(checkpoints.keys()):
            net.load_state_dict(checkpoints[it])
            net.eval()
            losses, accs, rates = [], [], []
            with torch.no_grad():
                for x, y in test_loader:
                    x, y = x.to(device), y.to(device)
                    spk1, mem2 = net(x)
                    test_loss = torch.zeros((1), dtype=torch.float, device=device)
                    for step in range(num_steps):
                        test_loss += loss(mem2[step], y)
                    losses.append(test_loss.item())
                    accs.append((mem2.sum(dim=0).argmax(1) == y).float().mean().item() * 100)
                    rates.append(spk1.mean(dim=(0, 1)).cpu().numpy())
            eval_results[it] = {"mean_test_loss": float(np.mean(losses)),
                                "mean_test_accuracy": float(np.mean(accs)),
                                "spk1_neuron_rates": np.mean(np.stack(rates), axis=0)}
            print(f"checkpoint {it}: test acc {np.mean(accs):.2f}%, test loss {np.mean(losses):.2f}")

        torch.save({
            "dt": dt, "seed": seed,
            "training_log": {"train_loss": loss_hist, "train_accuracy": acc_hist},
            "checkpoints": checkpoints,
            "eval_results": eval_results,
        }, fname(dt, seed))
        print(f"saved {fname(dt, seed)}")


def evaluate(state_dict, dt_train, dt_eval, mode, ck):
    net = Net(float(np.exp(-dt_eval / tau))).to(device)
    net.load_state_dict(state_dict)
    net.eval()
    src_dt = dt_train if mode == "padded" else dt_eval
    correct = total = 0
    with torch.no_grad():
        for x, y in test_batches(src_dt, ck):
            if mode == "padded":
                x = regrid(x, src_dt, dt_eval)
            _, mem2 = net(x.to(device))
            correct += int((mem2.sum(dim=0).argmax(1).cpu() == y).sum().item())
            total += y.numel()
    return 100.0 * correct / total


matrices = {mode: np.full((len(eval_dts), len(eval_dts), len(seeds)), np.nan)
            for mode in ("padded", "direct")}
train_acc = np.full((len(eval_dts), len(seeds)), np.nan)
for si, seed in enumerate(seeds):
    for ri, dt_train in enumerate(eval_dts):
        run = torch.load(fname(dt_train, seed), map_location="cpu", weights_only=False)
        ck = max(run["checkpoints"].keys())
        train_acc[ri, si] = run["eval_results"][ck]["mean_test_accuracy"]
        for mode in ("padded", "direct"):
            for ci, dt_eval in enumerate(eval_dts):
                acc = evaluate(run["checkpoints"][ck], dt_train, dt_eval, mode, ck)
                matrices[mode][ri, ci, si] = acc
                print(f"[{mode}] seed {seed}, train dt {dt_train} -> eval dt {dt_eval}: {acc:.2f}%")

np.savez(os.path.join(OUT_DIR, f"{NAME}_cross_dt.npz"), seeds=np.array(seeds),
         dts=np.array(eval_dts), padded=matrices["padded"], direct=matrices["direct"],
         train_acc=train_acc)

for mode in ("padded", "direct"):
    mean = matrices[mode].mean(axis=2)
    sem = matrices[mode].std(axis=2, ddof=1) / np.sqrt(len(seeds))
    print(f"{mode}: rows train dt {eval_dts}, columns eval dt {eval_dts}")
    for i in range(len(eval_dts)):
        print("   " + "   ".join(f"{mean[i, j]:.1f} +- {sem[i, j]:.1f}" for j in range(len(eval_dts))))
