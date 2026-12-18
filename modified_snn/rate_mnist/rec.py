import copy
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

NAME = "rate_mnist_rec_modified"
OUT_DIR = "."
DATA_PATH = "/tmp/data/mnist"
RUN_TRAINING = True

seeds = [6, 12, 18, 24, 30]
dt_values = [1, 0.1]
eval_dts = [1, 0.1]
T = 100
tau = 10
ip_rate = 50
THRESHOLD = 1.0
num_inputs, num_hidden, num_outputs = 28 * 28, 100, 10
batch_size = 128
learning_rate = 0.01
learning_rate_rec = 1e-3
num_epochs = 5

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.Grayscale(),
    transforms.ToTensor(),
    transforms.Normalize((0,), (1,))])
mnist_train = datasets.MNIST(DATA_PATH, train=True, download=True, transform=transform)
mnist_test = datasets.MNIST(DATA_PATH, train=False, download=True, transform=transform)
train_loader = DataLoader(Subset(mnist_train, torch.arange(45000)), batch_size=batch_size,
                          shuffle=False, drop_last=True)


def rate(data, num_steps, gain):
    time_data = data.repeat(tuple([num_steps] + torch.ones(len(data.size()), dtype=int).tolist())) * gain
    return torch.bernoulli(torch.clamp(time_data, min=0, max=1))


def test_subset(ck):
    g = torch.Generator().manual_seed(ck)
    perm = torch.randperm(len(mnist_test), generator=g)[:2048]
    return DataLoader(Subset(mnist_test, perm.tolist()), batch_size=batch_size,
                      shuffle=False, drop_last=True)


def test_batches(src_dt, ck):
    torch.manual_seed(1234)
    for data, y in test_subset(ck):
        yield rate(data, int(round(T / src_dt)), ip_rate * src_dt * 0.001), y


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


class ATan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mem):
        spk = (mem > 0).float()
        ctx.save_for_backward(mem)
        return spk

    @staticmethod
    def backward(ctx, grad_output):
        (mem,) = ctx.saved_tensors
        return 1 / (1 + (np.pi * mem).pow_(2)) * grad_output


spike_fn = ATan.apply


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
            cur1 = self.fc1(x[step].view(B, -1)) + self.fc1_rec(spk1) + bias_on * scale * self.b1
            mem1 = self.beta * mem1 + cur1
            spk1 = spike_fn(mem1 - THRESHOLD)
            mem1 = mem1 * (1 - spk1.detach())
            spk1_rec.append(spk1)
            cur2 = self.fc2(spk1) + bias_on * scale * self.b2
            mem2 = self.beta * mem2 + cur2
            mem2_rec.append(mem2)
            spk2 = spike_fn(mem2 - THRESHOLD)
            mem2 = mem2 * (1 - spk2.detach())
        return torch.stack(spk1_rec, dim=0), torch.stack(mem2_rec, dim=0)


def fname(dt, seed):
    return os.path.join(OUT_DIR, f"{NAME}_dt_{dt}_seed_{seed}.pt")


loss = nn.CrossEntropyLoss()

for dt in dt_values:
    for seed in seeds:
        if not RUN_TRAINING:
            continue
        print(f"seed {seed}, dt {dt} ms")
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        num_steps = int(T / dt)
        beta = np.exp(-(dt / tau), dtype="float32")
        net = Net(beta).to(device)
        optimizer = torch.optim.Adam([
            {"params": list(net.fc1.parameters()) + list(net.fc2.parameters()) + [net.b1, net.b2],
             "lr": learning_rate},
            {"params": net.fc1_rec.parameters(), "lr": learning_rate_rec},
        ], betas=(0.9, 0.999))

        counter = 0
        checkpoints, loss_hist, acc_hist = {}, [], []
        for epoch in range(num_epochs):
            for data, targets in train_loader:
                spike_data = rate(data, num_steps, ip_rate * dt * 0.001).to(device)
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
                for data, y in test_subset(it):
                    x = rate(data, num_steps, ip_rate * dt * 0.001).to(device)
                    y = y.to(device)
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
