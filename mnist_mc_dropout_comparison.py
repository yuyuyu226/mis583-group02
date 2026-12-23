"""MNIST comparison of Cosine Similarity and Min-Max with MC Dropout.

    python mnist_mc_dropout_comparison.py --smoke-test
    python mnist_mc_dropout_comparison.py
    python mnist_mc_dropout_comparison.py --normalization min-max

Both UA variants share the same raw last-layer gradient estimates,
the raw-dot compatibility filter, MC Dropout uncertainty, and training setup.
The Min-Max range is computed globally over class-pair candidates in each epoch.
MC Dropout estimates normalized epistemic uncertainty (proposal Eq. 16).
ER and original GradMix use the original deterministic model and classifiers.
"""

import argparse
import random
import itertools
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without requiring a GUI
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import Dataset, TensorDataset, DataLoader
from torchvision.datasets import MNIST

# ------------------------- Fixed experiment settings -------------------------
BASELINES = ["ER", "ER + GradMix"]
UA_METHODS = {
    "UA-GradMix (Cosine + MC)": "cosine",
    "UA-GradMix (Min-Max + MC)": "min-max",
}
METHODS = BASELINES + list(UA_METHODS)
DROPOUT_P = 0.2
MC_PASSES = 10
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 20
N_TRAIN_PER_CLASS = 5000
N_CLASS, N_TASKS, CLASSES_PER_TASK = 10, 5, 2
BATCH_SIZE = 64
REPLAY_PER_CLASS = 32
REPLAY_BATCH = 64
LR, MOMENTUM = 0.01, 0.9
MIXUP_ALPHA, LABEL_THR = 1.0, 0.5
ALPHA_G, ALPHA_U = 0.9, 0.1
GRAD_EPS = 1e-8
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SMOKE_TEST = False
DATA_ROOT = Path("./dataset/MNIST")
OUT = Path("results/mnist_mc_dropout_comparison")

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Original authors' model and baseline classifiers (unmodified).

class CustomTensorDataset(Dataset):
    def __init__(self, data, target, transform=None, target_transform=None):
        self.data = data
        self.target = target
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        x = self.data[index]

        if self.transform:
            x = self.transform(x)

        y = self.target[index]
        if self.target_transform:
            y = self.target_transform(y)

        return x, y

class NormalNN(nn.Module):
    def __init__(self, input_features, n_class, seed):
        super(NormalNN, self).__init__()

        self.input_features = input_features

        self.linear1 = nn.Linear(self.input_features, 256)
        self.linear2 = nn.Linear(256, 256)
        self.fc = nn.Linear(256, n_class)        

    def forward(self, x, freeze=False):
        if freeze:
            with torch.no_grad():
                self.eval()
                x = x.reshape(-1,self.input_features)
                x = F.relu(self.linear1(x))
                features = F.relu(self.linear2(x))
                self.train()

        else:
            x = x.reshape(-1,self.input_features)
            x = F.relu(self.linear1(x))
            features = F.relu(self.linear2(x))

        out = self.fc(features)

        return out, features

class DropoutNN(NormalNN):
    """Use Dropout in UA training from Task 2 and during MC passes."""

    def __init__(self, input_features, n_class, seed):
        super().__init__(input_features, n_class, seed)
        self.dropout_enabled = False

    def features(self, x):
        x = F.relu(self.linear1(x.reshape(-1, self.input_features)))
        return F.relu(self.linear2(x))

    def forward(self, x, freeze=False):
        if freeze:
            # Estimate gradients with a deterministic feature network.
            with torch.no_grad():
                features = self.features(x)
        else:
            features = self.features(x)
            if self.dropout_enabled and self.training:
                features = F.dropout(features, p=DROPOUT_P, training=True)
        return self.fc(features), features

    @torch.no_grad()
    def mc_uncertainty(self, x, seen_classes, passes):
        """Return [H(E[p]) - E[H(p])] / log(C) for each mixed image."""
        features = self.features(x)
        # Features before dropout are deterministic and can be computed once.
        features = features.unsqueeze(0).expand(passes, -1, -1)
        logits = self.fc(F.dropout(features, p=DROPOUT_P, training=True))
        log_probs = F.log_softmax(logits[..., :seen_classes], dim=-1)
        probs = log_probs.exp()
        mean_probs = probs.mean(dim=0)
        entropy_of_mean = -(mean_probs * mean_probs.clamp_min(torch.finfo(mean_probs.dtype).tiny).log()).sum(dim=-1)
        mean_entropy = -(probs * log_probs).sum(dim=-1).mean(dim=0)
        return ((entropy_of_mean - mean_entropy) / np.log(seen_classes)).clamp(0, 1)


class NNClassifier:
    def __init__(self, model, criterion, optimizer, optimizer_config):
        self.model = model
        self.optimizer = optimizer(self.model.parameters(), **optimizer_config)
        self.criterion = criterion
        self.LOSS = {'train': [], 'val': []}

    def fit(self, loader, epochs, device):
        for epoch in range(epochs):

            if epochs == 100:
                if epoch == 30:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 60:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 90:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            elif epochs == 250:
                if epoch == 100:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 150:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 200:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            total = 0.0
            tloss = 0
            self.model.train()
            for x, y in loader["train"]:
                if x.device.type == 'cpu':
                    x = x.to(device)

                total += y.shape[0]
                self.optimizer.zero_grad()
                outputs, _ = self.model(x)
                loss = self.criterion(outputs, y)
                loss.backward()
                self.optimizer.step()
                tloss += loss.item()

            self.LOSS['train'].append(tloss/total)

        return np.argmin(self.LOSS['train'])

    def evaluate(self, loader, device):
        eval_loss = 0.0
        output_dict = {'x': [], 'output': [], 'true_y': []}

        self.model.eval()
        with torch.no_grad():
            total = 0.0
            for x, y in loader:
                if x.device.type == 'cpu':
                    x = x.to(device)

                total += y.shape[0]
                outputs, _ = self.model(x)
                loss = self.criterion(outputs, y)
                eval_loss += loss.item()*y.shape[0]
                _, predicted = outputs.max(1)
                true = y.reshape(-1,1)

                output_dict['x'].append(x.detach().cpu().numpy().squeeze())
                output_dict['output'] = output_dict['output'] + [element.item() for element in predicted.flatten()]
                output_dict['true_y'] = output_dict['true_y'] + [element.item() for element in y.flatten()]

        return output_dict, float(eval_loss/total)

class NNClassifier_ER:
    def __init__(self, model, criterion, optimizer, optimizer_config):
        self.model = model
        self.optimizer = optimizer(self.model.parameters(), **optimizer_config)
        self.criterion = criterion
        self.LOSS = {'train': [], 'val': []}

    def fit(self, loader, epochs, sample_size, batch_size, device, train_transform):
        for epoch in range(epochs):

            if epochs == 100:
                if epoch == 30:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 60:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 90:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            elif epochs == 250:
                if epoch == 100:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 150:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 200:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            total = 0
            tloss = 0
            self.model.train()

            for x, y in loader["train"]:

                x_buffer = loader["buffer"][0]
                y_buffer = loader["buffer"][1]

                sample_ind = np.random.choice(len(x_buffer), sample_size, replace=False)
                x_buffer_sample = x_buffer[sample_ind]
                y_buffer_sample = y_buffer[sample_ind]

                x_buffer_sample = torch.Tensor(x_buffer_sample).to(device, dtype=torch.float32)
                y_buffer_sample = torch.Tensor(y_buffer_sample).to(device, dtype=torch.int64)

                buffer_ds = CustomTensorDataset(x_buffer_sample, y_buffer_sample, train_transform)
                buffer_loader = DataLoader(dataset=buffer_ds, batch_size=sample_size, shuffle=True)

                for x_buffer_batch, y_buffer_batch in buffer_loader:
                    x_group = torch.cat([x, x_buffer_batch], dim=0)
                    y_group = torch.cat([y, y_buffer_batch], dim=0)

                group_ds = TensorDataset(x_group, y_group)
                group_loader = DataLoader(dataset=group_ds, batch_size=batch_size, shuffle=True)

                for x1, y1 in group_loader:
                    total += y1.shape[0]
                    self.optimizer.zero_grad()
                    outputs, _ = self.model(x1)
                    loss = self.criterion(outputs, y1)
                    loss.backward()
                    self.optimizer.step()
                    tloss += loss.item()

            self.LOSS['train'].append(tloss/total)

        return np.argmin(self.LOSS['train'])

    def evaluate(self, loader, device):
        eval_loss = 0.0
        output_dict = {'x': [], 'output': [], 'true_y': []}

        self.model.eval()
        with torch.no_grad():
            total = 0.0
            for x, y in loader:
                total += y.shape[0]
                outputs, _ = self.model(x)
                loss = self.criterion(outputs, y)
                eval_loss += loss.item()*y.shape[0]
                _, predicted = outputs.max(1)
                true = y.reshape(-1,1)

                output_dict['x'].append(x.detach().cpu().numpy().squeeze())
                output_dict['output'] = output_dict['output'] + [element.item() for element in predicted.flatten()]
                output_dict['true_y'] = output_dict['true_y'] + [element.item() for element in y.flatten()]

        return output_dict, float(eval_loss/total)

class NNClassifier_GradMix:
    def __init__(self, model, criterion, optimizer, optimizer_config):
        self.model = model
        self.optimizer = optimizer(self.model.parameters(), **optimizer_config)
        self.criterion = criterion
        self.LOSS = {'train': [], 'val': []}

    def fit(self, loader, epochs, sample_size, batch_size, buffer_size, alpha, device, task_ind, n, thr, train_transform, mode):
        loss_sample = nn.CrossEntropyLoss(reduction='none')

        x_buffer, y_buffer = loader['buffer']
        x_curr, y_curr = loader['curr']

        buffer_class = list(range(torch.min(y_buffer).item(), torch.max(y_buffer).item()+1))
        curr_class = list(range(torch.min(y_curr).item(), torch.max(y_curr).item()+1))

        og_train_data = []
        og_train_label = []

        for c in buffer_class:
            og_train_data.append(x_buffer[y_buffer == c])
            og_train_label.append(y_buffer[y_buffer == c])

        for c in curr_class:
            og_train_data.append(x_curr[y_curr == c])
            og_train_label.append(y_curr[y_curr == c])

        n_max_class = self.model.fc.out_features
        n_class = len(buffer_class)+len(curr_class)
        classes = np.arange(n_class)
        mixup_comb = list(itertools.product(classes, classes))

        for epoch in range(epochs):

            if epochs == 100:
                if epoch == 30:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 60:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 90:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            elif epochs == 250:
                if epoch == 100:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 150:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 200:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            train_data = []
            train_label = og_train_label

            for i in range(len(og_train_data)):
                if len(x_curr.shape) == 3:
                    x = torch.empty((0, x_curr.size(1), x_curr.size(2)), dtype=torch.float32)
                elif len(x_curr.shape) == 4:
                    x = torch.empty((0, x_curr.size(1), x_curr.size(2), x_curr.size(3)), dtype=torch.float32)
                train_ds = CustomTensorDataset(og_train_data[i], og_train_label[i], train_transform)
                train_loader = DataLoader(dataset=train_ds, batch_size=sample_size, shuffle=False)
                for x_batch, y_batch in train_loader:
                    x = torch.cat([x, x_batch.cpu()], dim=0)
                train_data.append(x)

            all_grads = torch.empty((0, n_max_class+n_max_class*self.model.fc.in_features), device=device, dtype=torch.float32)

            for c in range(len(buffer_class)):
                xc = train_data[c]
                yc = train_label[c]

                xc = torch.Tensor(xc).to(device, dtype=torch.float32)
                yc = torch.Tensor(yc).to(device, dtype=torch.int64)

                self.model.zero_grad()

                out, emb = self.model(xc, freeze=True)
                loss = loss_sample(out, yc).sum()
                xc_l0_grads = torch.autograd.grad(loss, out)[0]
                xc_l0_expand = torch.repeat_interleave(xc_l0_grads, self.model.fc.in_features, dim=1)
                xc_l1_grads = xc_l0_expand * emb.repeat(1, n_max_class)

                xc_l0_grads = xc_l0_grads.mean(dim=0).view(1, -1)
                xc_l1_grads = xc_l1_grads.mean(dim=0).view(1, -1)

                xc_grads = torch.cat((xc_l0_grads, xc_l1_grads), dim=1)
                xc_grads = F.normalize(xc_grads, p=2, dim=1)

                all_grads = torch.cat((all_grads, xc_grads), dim=0)

            avg_grads = all_grads.mean(dim=0).view(1, -1)
            avg_grads = F.normalize(avg_grads, p=2, dim=1)

            lamb = np.random.beta(alpha, alpha)

            approx_dot_li = []
            dot_dict = {k: [] for k in range(n_class)}

            for mixup_class in mixup_comb:

                i = mixup_class[0]
                j = mixup_class[1]

                xi = train_data[i]
                yi = train_label[i]

                if i in curr_class:
                    rand_ind = random.sample(range(len(xi)), buffer_size)
                    xi = xi[rand_ind]
                    yi = yi[rand_ind]

                xi = torch.Tensor(xi).to(device, dtype=torch.float32)
                yi = torch.Tensor(yi).to(device, dtype=torch.int64)

                xj = train_data[j]
                yj = train_label[j]

                if j in curr_class:
                    rand_ind = random.sample(range(len(xj)), buffer_size)
                    xj = xj[rand_ind]
                    yj = yj[rand_ind]

                xj = torch.Tensor(xj).to(device, dtype=torch.float32)
                yj = torch.Tensor(yj).to(device, dtype=torch.int64)

                if (yi[0] >= task_ind*n and yj[0] < task_ind*n) and (lamb < thr):
                    lamb_y = 0
                elif (yi[0] < task_ind*n and yj[0] >= task_ind*n) and (1 - lamb < thr):
                    lamb_y = 1
                else:
                    lamb_y = lamb

                self.model.zero_grad()

                out_i, emb_i = self.model(xi, freeze=True)
                loss = loss_sample(out_i, yi).sum()
                xi_l0_grads = torch.autograd.grad(loss, out_i)[0]
                xi_l0_expand = torch.repeat_interleave(xi_l0_grads, self.model.fc.in_features, dim=1)

                self.model.zero_grad()

                out_j, emb_j = self.model(xj, freeze=True)
                loss = loss_sample(out_j, yj).sum()
                xj_l0_grads = torch.autograd.grad(loss, out_j)[0]
                xj_l0_expand = torch.repeat_interleave(xj_l0_grads, self.model.fc.in_features, dim=1)

                out_i = F.softmax(out_i, dim=1)
                out_j = F.softmax(out_j, dim=1)

                out_mixup = torch.pow(out_i, lamb) * torch.pow(out_j, 1-lamb)
                out_mixup = torch.div(out_mixup, torch.sum(out_mixup, 1).view(-1,1))

                emb_mixup = lamb * emb_i + (1 - lamb) * emb_j

                approx_l0_grads = lamb_y * (out_mixup - F.one_hot(yi, num_classes=n_max_class)) + (1 - lamb_y) * (out_mixup - F.one_hot(yj, num_classes=n_max_class))
                approx_l0_expand = torch.repeat_interleave(approx_l0_grads, self.model.fc.in_features, dim=1)

                approx_l1_grads = approx_l0_expand * emb_mixup.repeat(1, n_max_class)
                approx_grads = torch.cat((approx_l0_grads, approx_l1_grads), dim=1)

                avg_approx_grads = approx_grads.mean(dim=0).view(1, -1)
                avg_approx_grads = F.normalize(avg_approx_grads, p=2, dim=1)

                approx_dot = torch.dot(avg_grads.view(-1), avg_approx_grads.view(-1)).item()
                approx_dot_li.append(approx_dot)
                dot_dict[i].append(approx_dot)

            if mode == 'max':
                best_comb = [(i, np.argmax(dot_dict[i])) for i in range(n_class)]
                best_dict = dict(best_comb)

            elif mode == 'pos':
                pos_comb = [(i, np.where(np.array(dot_dict[i]) >= 0)[0]) for i in range(n_class)]
                pos_dict = dict(pos_comb)
                pos_dict = {k: v for k, v in pos_dict.items() if len(v) > 0}

            neg_comb = {mixup_comb[i] for i in range(len(approx_dot_li)) if approx_dot_li[i] < 0}

            total = 0
            tloss = 0
            self.model.train()

            for x, y in loader["train"]:

                x_buffer = loader["buffer"][0]
                y_buffer = loader["buffer"][1]

                x_buffer = torch.Tensor(x_buffer).to(device, dtype=torch.float32)
                y_buffer = torch.Tensor(y_buffer).to(device, dtype=torch.int64)

                sample_ind = np.random.choice(len(x_buffer), sample_size, replace=False)
                x_buffer_sample = x_buffer[sample_ind]
                y_buffer_sample = y_buffer[sample_ind]

                x_buffer_sample = torch.Tensor(x_buffer_sample).to(device, dtype=torch.float32)
                y_buffer_sample = torch.Tensor(y_buffer_sample).to(device, dtype=torch.int64)

                buffer_ds = CustomTensorDataset(x_buffer_sample, y_buffer_sample, train_transform)
                buffer_loader = DataLoader(dataset=buffer_ds, batch_size=sample_size, shuffle=True)

                for x_buffer_batch, y_buffer_batch in buffer_loader:
                    x_group = torch.cat([x, x_buffer_batch], dim=0)
                    y_group = torch.cat([y, y_buffer_batch], dim=0)

                group_ds = TensorDataset(x_group, y_group)
                group_loader = DataLoader(dataset=group_ds, batch_size=batch_size, shuffle=True)

                for x1, y1 in group_loader:

                    shuffle_index = torch.randperm(x1.size()[0])

                    x_shuffle = x1[shuffle_index]
                    y_shuffle = y1[shuffle_index]

                    lamb = np.random.beta(alpha, alpha)
                    lamb_y = []

                    for ind in range(len(x1)):

                        if (y1[ind].item(), y_shuffle[ind].item()) in neg_comb:

                            if mode == 'og':
                                x_shuffle[ind] = x1[ind]
                                y_shuffle[ind] = y1[ind]

                            elif mode == 'pos':
                                if y1[ind].item() in pos_dict.keys():
                                    pos_class = random.choice(pos_dict[y1[ind].item()])
                                    rand_ind = random.randrange(len(train_data[pos_class]))
                                    x_pos = train_data[pos_class][rand_ind]
                                    y_pos = train_label[pos_class][rand_ind]
                                    x_shuffle[ind] = x_pos
                                    y_shuffle[ind] = y_pos

                            elif mode == 'max':
                                best_class = best_dict[y1[ind].item()]
                                rand_ind = random.randrange(len(train_data[best_class]))
                                x_best = train_data[best_class][rand_ind]
                                y_best = train_label[best_class][rand_ind]
                                x_shuffle[ind] = x_best
                                y_shuffle[ind] = y_best

                        if (y1[ind] >= task_ind*n and y_shuffle[ind] < task_ind*n) and (lamb < thr):
                            lamb_y.append(0)
                        elif (y1[ind] < task_ind*n and y_shuffle[ind] >= task_ind*n) and (1 - lamb < thr):
                            lamb_y.append(1)
                        else:
                            lamb_y.append(lamb)

                    lamb_y = torch.from_numpy(np.array(lamb_y)).to(device, dtype=torch.float32)

                    x_mixup = lamb * x1 + (1 - lamb) * x_shuffle

                    total += y1.shape[0]
                    self.optimizer.zero_grad()
                    outputs, _ = self.model(x_mixup)

                    if thr == 0:
                        loss = lamb * self.criterion(outputs, y1) + (1 - lamb) * self.criterion(outputs, y_shuffle)
                    else:
                        loss = (torch.dot(lamb_y, loss_sample(outputs, y1)) + torch.dot(1 - lamb_y, loss_sample(outputs, y_shuffle)))/len(lamb_y)

                    loss.backward()
                    self.optimizer.step()
                    tloss += loss.item()

            self.LOSS['train'].append(tloss/total)

        return np.argmin(self.LOSS['train'])

    def evaluate(self, loader, device):
        eval_loss = 0.0
        output_dict = {'x': [], 'output': [], 'true_y': []}

        self.model.eval()
        with torch.no_grad():
            total = 0.0
            for x, y in loader:
                total += y.shape[0]
                outputs, _ = self.model(x)
                loss = self.criterion(outputs, y)
                eval_loss += loss.item()*y.shape[0]
                _, predicted = outputs.max(1)
                true = y.reshape(-1,1)

                output_dict['x'].append(x.detach().cpu().numpy().squeeze())
                output_dict['output'] = output_dict['output'] + [element.item() for element in predicted.flatten()]
                output_dict['true_y'] = output_dict['true_y'] + [element.item() for element in y.flatten()]

        return output_dict, float(eval_loss/total)

# Proposed UA-GradMix: same training loss, uncertainty-aware partner ranking.

def select_ua_partners(raw_dot, cosine, uncertainty, normalization, alpha_g, alpha_u, eps):
    """Rank partners for each anchor class, applying the same raw-dot gate."""
    raw_dot = np.asarray(raw_dot, dtype=float)
    cosine = np.asarray(cosine, dtype=float)
    uncertainty = np.asarray(uncertainty, dtype=float)
    if raw_dot.shape != cosine.shape or raw_dot.shape != uncertainty.shape:
        raise ValueError("Gradient and uncertainty matrices must have the same shape.")

    finite_dot = np.isfinite(raw_dot)
    if normalization == "min-max":
        finite_scores = raw_dot[finite_dot]
        gradient = np.zeros_like(raw_dot)
        if finite_scores.size:
            minimum, maximum = finite_scores.min(), finite_scores.max()
            gradient[finite_dot] = (finite_scores - minimum) / (maximum - minimum + eps)
    elif normalization == "cosine":
        gradient = (np.clip(cosine, -1, 1) + 1) / 2
    else:
        raise ValueError(f"Unknown gradient normalization: {normalization}")

    score = alpha_g * gradient + alpha_u * np.clip(uncertainty, 0, 1)
    valid = (raw_dot >= -eps) & finite_dot & np.isfinite(cosine) & np.isfinite(uncertainty)
    score = np.where(valid, score, -np.inf)
    return {i: int(np.argmax(score[i])) if valid[i].any() else None
            for i in range(len(score))}


class NNClassifier_UA_GradMix(NNClassifier_GradMix):
    def fit(self, loader, epochs, sample_size, batch_size, buffer_size, alpha, device, task_ind, n, thr, train_transform, mode, alpha_g=0.7, alpha_u=0.3, eps=1e-8, normalization="min-max", mc_passes=10):
        loss_sample = nn.CrossEntropyLoss(reduction='none')

        x_buffer, y_buffer = loader['buffer']
        x_curr, y_curr = loader['curr']

        buffer_class = list(range(torch.min(y_buffer).item(), torch.max(y_buffer).item()+1))
        curr_class = list(range(torch.min(y_curr).item(), torch.max(y_curr).item()+1))

        og_train_data = []
        og_train_label = []

        for c in buffer_class:
            og_train_data.append(x_buffer[y_buffer == c])
            og_train_label.append(y_buffer[y_buffer == c])

        for c in curr_class:
            og_train_data.append(x_curr[y_curr == c])
            og_train_label.append(y_curr[y_curr == c])

        n_max_class = self.model.fc.out_features
        n_class = len(buffer_class)+len(curr_class)
        classes = np.arange(n_class)
        mixup_comb = list(itertools.product(classes, classes))

        for epoch in range(epochs):

            if epochs == 100:
                if epoch == 30:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 60:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 90:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            elif epochs == 250:
                if epoch == 100:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 150:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10
                elif epoch == 200:
                    for group in self.optimizer.param_groups:
                        group['lr'] /= 10

            train_data = []
            train_label = og_train_label

            for i in range(len(og_train_data)):
                if len(x_curr.shape) == 3:
                    x = torch.empty((0, x_curr.size(1), x_curr.size(2)), dtype=torch.float32)
                elif len(x_curr.shape) == 4:
                    x = torch.empty((0, x_curr.size(1), x_curr.size(2), x_curr.size(3)), dtype=torch.float32)
                train_ds = CustomTensorDataset(og_train_data[i], og_train_label[i], train_transform)
                train_loader = DataLoader(dataset=train_ds, batch_size=sample_size, shuffle=False)
                for x_batch, y_batch in train_loader:
                    x = torch.cat([x, x_batch.cpu()], dim=0)
                train_data.append(x)

            all_grads = torch.empty((0, n_max_class+n_max_class*self.model.fc.in_features), device=device, dtype=torch.float32)

            for c in range(len(buffer_class)):
                xc = train_data[c]
                yc = train_label[c]

                xc = torch.Tensor(xc).to(device, dtype=torch.float32)
                yc = torch.Tensor(yc).to(device, dtype=torch.int64)

                with torch.no_grad():
                    out, emb = self.model(xc, freeze=True)
                    xc_l0_grads = F.softmax(out, dim=1) - F.one_hot(yc, num_classes=n_max_class)
                xc_l0_expand = torch.repeat_interleave(xc_l0_grads, self.model.fc.in_features, dim=1)
                xc_l1_grads = xc_l0_expand * emb.repeat(1, n_max_class)

                xc_l0_grads = xc_l0_grads.mean(dim=0).view(1, -1)
                xc_l1_grads = xc_l1_grads.mean(dim=0).view(1, -1)

                xc_grads = torch.cat((xc_l0_grads, xc_l1_grads), dim=1)

                all_grads = torch.cat((all_grads, xc_grads), dim=0)

            buffer_gradient = all_grads.mean(dim=0)
            buffer_norm = buffer_gradient.norm()

            lamb = np.random.beta(alpha, alpha)

            raw_dot_scores = []
            cosine_scores = []
            uncertainty_scores = []

            for mixup_class in mixup_comb:

                i = mixup_class[0]
                j = mixup_class[1]

                xi = train_data[i]
                yi = train_label[i]

                if i in curr_class:
                    rand_ind = random.sample(range(len(xi)), buffer_size)
                    xi = xi[rand_ind]
                    yi = yi[rand_ind]

                xi = torch.Tensor(xi).to(device, dtype=torch.float32)
                yi = torch.Tensor(yi).to(device, dtype=torch.int64)

                xj = train_data[j]
                yj = train_label[j]

                if j in curr_class:
                    rand_ind = random.sample(range(len(xj)), buffer_size)
                    xj = xj[rand_ind]
                    yj = yj[rand_ind]

                xj = torch.Tensor(xj).to(device, dtype=torch.float32)
                yj = torch.Tensor(yj).to(device, dtype=torch.int64)

                if (yi[0] >= task_ind*n and yj[0] < task_ind*n) and (lamb < thr):
                    lamb_y = 0
                elif (yi[0] < task_ind*n and yj[0] >= task_ind*n) and (1 - lamb < thr):
                    lamb_y = 1
                else:
                    lamb_y = lamb

                # Closed-form last-layer gradients only need logits and features.
                with torch.no_grad():
                    out_i, emb_i = self.model(xi, freeze=True)
                    out_j, emb_j = self.model(xj, freeze=True)

                out_mixup = F.softmax(lamb * out_i + (1-lamb) * out_j, dim=1)

                emb_mixup = lamb * emb_i + (1 - lamb) * emb_j

                approx_l0_grads = lamb_y * (out_mixup - F.one_hot(yi, num_classes=n_max_class)) + (1 - lamb_y) * (out_mixup - F.one_hot(yj, num_classes=n_max_class))
                approx_l0_expand = torch.repeat_interleave(approx_l0_grads, self.model.fc.in_features, dim=1)

                approx_l1_grads = approx_l0_expand * emb_mixup.repeat(1, n_max_class)
                approx_grads = torch.cat((approx_l0_grads, approx_l1_grads), dim=1)

                mixed_gradient = approx_grads.mean(dim=0)
                raw_dot = torch.dot(buffer_gradient, mixed_gradient)
                cosine = raw_dot / (buffer_norm * mixed_gradient.norm() + eps)
                uncertainty = self.model.mc_uncertainty(lamb * xi + (1-lamb) * xj, n_class, mc_passes)
                raw_dot_scores.append(raw_dot.item())
                cosine_scores.append(cosine.item())
                uncertainty_scores.append(uncertainty.mean().item())

            matrix_shape = (n_class, n_class)
            best_dict = select_ua_partners(
                np.asarray(raw_dot_scores).reshape(matrix_shape),
                np.asarray(cosine_scores).reshape(matrix_shape),
                np.asarray(uncertainty_scores).reshape(matrix_shape),
                normalization, alpha_g, alpha_u, eps,
            )

            total = 0
            tloss = 0
            self.model.train()

            for x, y in loader["train"]:

                x_buffer = loader["buffer"][0]
                y_buffer = loader["buffer"][1]

                x_buffer = torch.Tensor(x_buffer).to(device, dtype=torch.float32)
                y_buffer = torch.Tensor(y_buffer).to(device, dtype=torch.int64)

                sample_ind = np.random.choice(len(x_buffer), sample_size, replace=False)
                x_buffer_sample = x_buffer[sample_ind]
                y_buffer_sample = y_buffer[sample_ind]

                x_buffer_sample = torch.Tensor(x_buffer_sample).to(device, dtype=torch.float32)
                y_buffer_sample = torch.Tensor(y_buffer_sample).to(device, dtype=torch.int64)

                buffer_ds = CustomTensorDataset(x_buffer_sample, y_buffer_sample, train_transform)
                buffer_loader = DataLoader(dataset=buffer_ds, batch_size=sample_size, shuffle=True)

                for x_buffer_batch, y_buffer_batch in buffer_loader:
                    x_group = torch.cat([x, x_buffer_batch], dim=0)
                    y_group = torch.cat([y, y_buffer_batch], dim=0)

                group_ds = TensorDataset(x_group, y_group)
                group_loader = DataLoader(dataset=group_ds, batch_size=batch_size, shuffle=True)

                for x1, y1 in group_loader:

                    shuffle_index = torch.randperm(x1.size()[0])

                    x_shuffle = x1[shuffle_index]
                    y_shuffle = y1[shuffle_index]

                    lamb = np.random.beta(alpha, alpha)
                    lamb_y = []

                    for ind in range(len(x1)):

                        anchor = y1[ind].item()
                        best_class = best_dict[anchor]
                        if best_class is None:
                            # No valid candidate: keep the original sample, no mixup.
                            x_shuffle[ind] = x1[ind]
                            y_shuffle[ind] = y1[ind]
                        elif y_shuffle[ind].item() != best_class:
                            rand_ind = random.randrange(len(train_data[best_class]))
                            x_shuffle[ind] = train_data[best_class][rand_ind]
                            y_shuffle[ind] = train_label[best_class][rand_ind]

                        if (y1[ind] >= task_ind*n and y_shuffle[ind] < task_ind*n) and (lamb < thr):
                            lamb_y.append(0)
                        elif (y1[ind] < task_ind*n and y_shuffle[ind] >= task_ind*n) and (1 - lamb < thr):
                            lamb_y.append(1)
                        else:
                            lamb_y.append(lamb)

                    lamb_y = torch.from_numpy(np.array(lamb_y)).to(device, dtype=torch.float32)

                    x_mixup = lamb * x1 + (1 - lamb) * x_shuffle

                    total += y1.shape[0]
                    self.optimizer.zero_grad()
                    outputs, _ = self.model(x_mixup)

                    if thr == 0:
                        loss = lamb * self.criterion(outputs, y1) + (1 - lamb) * self.criterion(outputs, y_shuffle)
                    else:
                        loss = (torch.dot(lamb_y, loss_sample(outputs, y1)) + torch.dot(1 - lamb_y, loss_sample(outputs, y_shuffle)))/len(lamb_y)

                    loss.backward()
                    self.optimizer.step()
                    tloss += loss.item()

            self.LOSS['train'].append(tloss/total)

        return np.argmin(self.LOSS['train'])

# Dataset setup and shared training.

def load_data():
    """Use original author preprocessing and the first 5000 items/class."""
    global train_x_by_class, train_y_by_class, test_x_by_class, test_y_by_class
    train_raw = MNIST(str(DATA_ROOT), train=True, download=True)
    test_raw = MNIST(str(DATA_ROOT), train=False, download=True)

    def preprocess(ds):
        return (ds.data.float() / 255.0 - MNIST_MEAN) / MNIST_STD, ds.targets.long()

    x_train, y_train = preprocess(train_raw)
    x_test, y_test = preprocess(test_raw)
    train_x_by_class = [x_train[y_train == c][:N_TRAIN_PER_CLASS].contiguous() for c in range(N_CLASS)]
    train_y_by_class = [y_train[y_train == c][:N_TRAIN_PER_CLASS].contiguous() for c in range(N_CLASS)]
    test_x_by_class = [x_test[y_test == c].contiguous() for c in range(N_CLASS)]
    test_y_by_class = [y_test[y_test == c].contiguous() for c in range(N_CLASS)]
    assert all(len(x) == N_TRAIN_PER_CLASS for x in train_x_by_class)
    assert len(x_test) == 10000
    print("Train:", sum(map(len, train_x_by_class)), "Test:", len(x_test))
    for task in range(N_TASKS):
        print(f"Task {task+1}: classes {2*task}, {2*task+1}")

def make_replay_exemplars(seed):
    generator = torch.Generator().manual_seed(seed)
    ids = [torch.randperm(len(x), generator=generator)[:REPLAY_PER_CLASS] for x in train_x_by_class]
    return [(train_x_by_class[c][idx], train_y_by_class[c][idx]) for c,idx in enumerate(ids)]

@torch.no_grad()
def evaluate_seen(model, seen):
    model.eval()
    class_acc = np.full(N_CLASS, np.nan)
    for c in range(seen):
        correct = 0
        loader = DataLoader(TensorDataset(test_x_by_class[c], test_y_by_class[c]),
                            batch_size=BATCH_SIZE, shuffle=False)
        for x, y in loader:
            logits, _ = model(x.to(DEVICE))
            correct += (logits.argmax(1) == y.to(DEVICE)).sum().item()
        class_acc[c] = correct / len(test_y_by_class[c])
    return class_acc

def run_one(method, seed):
    seed_everything(seed)
    model_type = DropoutNN if method in UA_METHODS else NormalNN
    model = model_type(input_features=784, n_class=N_CLASS, seed=seed).to(DEVICE)
    exemplar = make_replay_exemplars(seed)
    buffer_x = torch.empty((0,28,28), dtype=torch.float32)
    buffer_y = torch.empty((0,), dtype=torch.long)
    matrix = np.full((N_TASKS, N_TASKS), np.nan)
    class_rows, stage_rows = [], []
    optim_cfg = {"lr": LR, "momentum": MOMENTUM}
    criterion = nn.CrossEntropyLoss(reduction="mean")
    for task in range(N_TASKS):
        start, stop = task*CLASSES_PER_TASK, (task+1)*CLASSES_PER_TASK
        x = torch.cat(train_x_by_class[start:stop]).to(DEVICE)
        y = torch.cat(train_y_by_class[start:stop]).to(DEVICE)
        # Task shuffle schedule is the same for all methods and independent of
        # method-specific RNG consumption. Internal training uses original code.
        gen = torch.Generator().manual_seed(seed * 100 + task)
        train_loader = DataLoader(CustomTensorDataset(x, y), batch_size=BATCH_SIZE,
                                  shuffle=True, generator=gen, num_workers=0)
        loader = {"train":train_loader, "val":train_loader}
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if task == 0:
            clf = NNClassifier(model, criterion, optim.SGD, optim_cfg)
            clf.fit(loader, epochs=EPOCHS, device=DEVICE)
        else:
            assert len(buffer_y) == start * REPLAY_PER_CLASS
            loader["buffer"] = (buffer_x, buffer_y)
            if method == "ER":
                clf = NNClassifier_ER(model, criterion, optim.SGD, optim_cfg)
                clf.fit(loader, epochs=EPOCHS, sample_size=REPLAY_BATCH,
                        batch_size=BATCH_SIZE, device=DEVICE, train_transform=None)
            else:
                loader["curr"] = (x,y)
                kwargs = dict(epochs=EPOCHS, sample_size=REPLAY_BATCH, batch_size=BATCH_SIZE,
                              buffer_size=REPLAY_PER_CLASS, alpha=MIXUP_ALPHA, device=DEVICE,
                              task_ind=task, n=CLASSES_PER_TASK, thr=LABEL_THR,
                              train_transform=None, mode="max")
                if method == "ER + GradMix":
                    clf = NNClassifier_GradMix(model, criterion, optim.SGD, optim_cfg)
                elif method in UA_METHODS:
                    model.dropout_enabled = True
                    clf = NNClassifier_UA_GradMix(model, criterion, optim.SGD, optim_cfg)
                    kwargs.update(alpha_g=ALPHA_G, alpha_u=ALPHA_U, eps=GRAD_EPS,
                                  normalization=UA_METHODS[method], mc_passes=MC_PASSES)
                else:
                    raise ValueError(method)
                clf.fit(loader, **kwargs)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - t0
        acc = evaluate_seen(model, stop)
        for old_task in range(task+1):
            lo = old_task*CLASSES_PER_TASK
            matrix[task,old_task] = np.mean(acc[lo:lo+CLASSES_PER_TASK])
        avg_acc = np.nanmean(matrix[task])
        forgetting = np.mean([np.max(matrix[j:task+1,j])-matrix[task,j] for j in range(task)]) if task else 0.
        stage_rows.append(dict(method=method, seed=seed, task=task+1,
                               accuracy=avg_acc, forgetting=forgetting,
                               old_accuracy=np.mean(matrix[task,:task]) if task else np.nan,
                               new_accuracy=matrix[task,task], train_seconds=seconds))
        for c in range(stop):
            class_rows.append(dict(method=method, seed=seed, task=task+1, label=c, accuracy=acc[c]))
        print(f"{method:17s} | seed {seed} | Task {task+1} | Acc {100*avg_acc:.2f}% | Forget {100*forgetting:.2f}% | {seconds:.1f}s", flush=True)
        # Add only the just-learned classes; no future classes enter the buffer.
        for c in range(start, stop):
            bx, by = exemplar[c]
            buffer_x = torch.cat((buffer_x, bx))
            buffer_y = torch.cat((buffer_y, by))
    final_acc=np.nanmean(matrix[-1])
    avg_acc=np.nanmean(np.nanmean(matrix,axis=1))
    avg_forgetting=stage_rows[-1]["forgetting"]
    bwt=np.mean([matrix[-1,j]-matrix[j,j] for j in range(N_TASKS-1)])
    result=dict(method=method,seed=seed,average_accuracy=avg_acc,final_accuracy=final_acc,
                average_forgetting=avg_forgetting,bwt=bwt,
                train_seconds=sum(row["train_seconds"] for row in stage_rows))
    matrix_rows=[dict(method=method,seed=seed,after_task=i+1,test_task=j+1,accuracy=matrix[i,j])
                 for i in range(N_TASKS) for j in range(i+1)]
    return result, stage_rows, class_rows, matrix_rows

def create_plots(output_dir):
    """Read completed CSVs and produce publication-ready comparison figures."""
    output_dir = Path(output_dir)
    result_df = pd.read_csv(output_dir / "per_seed.csv")
    stage_df = pd.read_csv(output_dir / "per_task.csv")
    matrix_df = pd.read_csv(output_dir / "task_accuracy_matrix.csv")
    methods = [method for method in METHODS if method in result_df.method.values]
    metrics = ["average_accuracy", "final_accuracy", "average_forgetting", "bwt", "train_seconds"]
    colors_by_method = dict(zip(BASELINES + list(UA_METHODS),
                                ["#64748B", "#2563EB", "#E47728", "#1D8B71"]))
    colors = [colors_by_method[method] for method in methods]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"})

    summary_rows = []
    for method in methods:
        values = result_df[result_df.method == method]
        if values.empty:
            raise ValueError(f"No completed results for {method}")
        row = {"method": method, "n_seeds": len(values)}
        for metric in metrics:
            row[metric + "_mean"] = values[metric].mean()
            row[metric + "_std"] = values[metric].std(ddof=0)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary.csv", index=False)
    formatted = pd.DataFrame({"Method": summary.method, "Seeds": summary.n_seeds})
    for metric in metrics:
        scale = 1 if metric == "train_seconds" else 100
        formatted[metric] = [f"{mu*scale:.2f} ± {sd*scale:.2f}" for mu, sd in
                             zip(summary[metric+"_mean"], summary[metric+"_std"])]
    print("\nFinal comparison (mean ± population SD; percentages except time in seconds)")
    print(formatted.to_string(index=False))

    # Figure 1: performance and forgetting as tasks arrive.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for method, color in zip(methods, colors):
        group = stage_df[stage_df.method == method].groupby("task")
        for ax, metric, title in zip(
            axes, ["accuracy", "forgetting"],
            ["Accuracy after each task (higher is better)",
             "Average forgetting (lower is better)"],
        ):
            mean = group[metric].mean() * 100
            std = group[metric].std(ddof=0) * 100
            x = mean.index.to_numpy()
            avg, sd = mean.to_numpy(), std.to_numpy()
            ax.plot(x, avg, color=color, marker="o", linewidth=2, label=method)
            ax.fill_between(x, np.maximum(0, avg-sd), np.minimum(100, avg+sd),
                            color=color, alpha=0.15)
            ax.set(xlabel="Task", ylabel="%", title=title, xticks=range(1,N_TASKS+1),
                   ylim=(0, 105))
            ax.grid(axis="y", alpha=.22)
            ax.legend(loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir/"accuracy_forgetting.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: final accuracy, average accuracy, forgetting, BWT and time.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    titles = ["Average accuracy (↑)", "Final accuracy (↑)", "Average forgetting (↓)",
              "Backward transfer (↑)", "Total training time (↓)"]
    display_labels = dict(zip(BASELINES + list(UA_METHODS),
                              ["ER", "ER + GradMix", "UA-GradMix\nCosine + MC", "UA-GradMix\nMin-Max + MC"]))
    short_labels = [display_labels[method] for method in methods]
    for ax, metric, title in zip(axes, metrics, titles):
        scale = 1 if metric == "train_seconds" else 100
        avg = summary[metric+"_mean"].to_numpy()*scale
        sd = summary[metric+"_std"].to_numpy()*scale
        bars = ax.bar(range(len(methods)), avg, yerr=sd, color=colors,
                      capsize=4, width=.62, error_kw={"elinewidth":1.2})
        ax.set_xticks(range(len(methods)), short_labels)
        ax.set_title(title)
        ax.set_ylabel("Seconds" if metric == "train_seconds" else "%")
        ax.axhline(0, color="#475569", linewidth=.7)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        lo, hi = min(0, float(np.min(avg-sd))), max(0, float(np.max(avg+sd)))
        span = max(hi-lo, 1.)
        ax.set_ylim(lo-0.16*span if lo<0 else 0, hi+0.23*span)
        for bar, value, err in zip(bars, avg, sd):
            ax.annotate(f"{value:.2f}", (bar.get_x()+bar.get_width()/2, value+err if value>=0 else value-err),
                        xytext=(0,5 if value>=0 else -5), textcoords="offset points",
                        ha="center", va="bottom" if value>=0 else "top", fontsize=9)
    axes[-1].axis("off")
    fig.suptitle("MNIST main experiment · mean ± standard deviation", fontsize=15)
    fig.tight_layout()
    fig.savefig(output_dir/"method_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: mean task-wise accuracy matrix for each method.
    fig, axes = plt.subplots(1, len(methods), figsize=(4 * len(methods) + 1, 4.8), layout="constrained")
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#F1F5F9")
    for ax, method in zip(axes, methods):
        group = matrix_df[matrix_df.method == method]
        pivot = group.pivot_table(index="after_task", columns="test_task", values="accuracy", aggfunc="mean")
        matrix = pivot.reindex(index=range(1,N_TASKS+1), columns=range(1,N_TASKS+1)).to_numpy()*100
        im = ax.imshow(np.ma.masked_invalid(matrix), vmin=0, vmax=100, cmap=cmap)
        for i in range(N_TASKS):
            for j in range(N_TASKS):
                if np.isfinite(matrix[i,j]):
                    ax.text(j, i, f"{matrix[i,j]:.1f}", ha="center", va="center",
                            color="white" if matrix[i,j] > 60 else "#0F172A", fontsize=9)
        ax.set_title(method)
        ax.set(xlabel="Evaluated task", ylabel="After training task",
               xticks=range(N_TASKS), yticks=range(N_TASKS),
               xticklabels=range(1,N_TASKS+1), yticklabels=range(1,N_TASKS+1))
    fig.colorbar(im, ax=axes, label="Accuracy (%)", shrink=.85)
    fig.savefig(output_dir/"task_accuracy_heatmaps.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved results and comparison figures to {output_dir.resolve()}")


def main():
    global DEVICE, SMOKE_TEST, SEEDS, EPOCHS, N_TRAIN_PER_CLASS, DATA_ROOT, OUT, METHODS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Quick check with one seed, one epoch and 64 samples per class.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="Choose auto-detected CUDA, CPU, or require CUDA.")
    parser.add_argument("--data-root", type=Path, default=Path("./dataset/MNIST"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--plots-only", action="store_true",
                        help="Regenerate plots from saved CSV files without training.")
    parser.add_argument("--normalization", choices=["both", "cosine", "min-max"], default="both",
                        help="Run both UA variants or choose one; both baselines are included.")
    args = parser.parse_args()
    SMOKE_TEST = args.smoke_test
    profile = "mnist_mc_dropout_smoke" if SMOKE_TEST else "mnist_mc_dropout_comparison"
    if args.normalization != "both":
        profile += "_" + args.normalization.replace("-", "_")
    OUT = args.output_dir or Path("results") / profile
    METHODS = BASELINES + [method for method, rule in UA_METHODS.items()
                           if args.normalization in ("both", rule)]
    if args.plots_only:
        create_plots(OUT)
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.")
    DEVICE = torch.device("cuda:0" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    DATA_ROOT = args.data_root
    if SMOKE_TEST:
        SEEDS, EPOCHS, N_TRAIN_PER_CLASS = [0], 1, 64
    assert np.isclose(ALPHA_G + ALPHA_U, 1) and min(ALPHA_G, ALPHA_U) >= 0
    assert N_TRAIN_PER_CLASS >= REPLAY_PER_CLASS
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE} | Seeds: {SEEDS} | Epochs/task: {EPOCHS} | Smoke test: {SMOKE_TEST}", flush=True)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(DEVICE))
    load_data()
    settings = dict(dataset="MNIST", methods=METHODS, seeds=SEEDS, epochs=EPOCHS,
        train_per_class=N_TRAIN_PER_CLASS, tasks=N_TASKS, classes_per_task=CLASSES_PER_TASK,
        batch_size=BATCH_SIZE, replay_per_class=REPLAY_PER_CLASS, replay_batch=REPLAY_BATCH,
        lr=LR, momentum=MOMENTUM, mixup_alpha=MIXUP_ALPHA, label_threshold=LABEL_THR,
        alpha_g=ALPHA_G, alpha_u=ALPHA_U, grad_eps=GRAD_EPS,
        gradient_normalization={method: UA_METHODS[method] for method in METHODS if method in UA_METHODS},
        compatibility_filter="raw_dot", min_max_scope="all_epoch_class_pair_candidates",
        uncertainty="mc_dropout_normalized_mutual_information", mc_passes=MC_PASSES,
        dropout_p=DROPOUT_P, dropout_first_training_task=2, dropout_during_evaluation=False,
        smoke_test=SMOKE_TEST, torch_version=torch.__version__, device=str(DEVICE))
    (OUT/"settings.json").write_text(json.dumps(settings, indent=2))

    results, stages, class_results, matrices = [], [], [], []
    for seed in SEEDS:
        for method in METHODS:
            result, stage, classes, matrix = run_one(method, seed)
            results.append(result)
            stages.extend(stage)
            class_results.extend(classes)
            matrices.extend(matrix)
            pd.DataFrame(results).to_csv(OUT/"per_seed.csv", index=False)
            pd.DataFrame(stages).to_csv(OUT/"per_task.csv", index=False)
            pd.DataFrame(class_results).to_csv(OUT/"per_class.csv", index=False)
            pd.DataFrame(matrices).to_csv(OUT/"task_accuracy_matrix.csv", index=False)
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    # Check that Task 1 (no replay/mixup) was actually identical.
    stage_df = pd.DataFrame(stages)
    initial = stage_df[stage_df.task == 1].pivot(index="seed",columns="method",values="accuracy")
    assert np.allclose(initial.to_numpy(), initial.to_numpy()[:, :1]), "Task 1 differs across methods"
    print("Finished:", OUT.resolve())
    create_plots(OUT)


if __name__ == "__main__":
    main()

