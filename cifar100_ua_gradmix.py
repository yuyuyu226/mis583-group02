import torch
import torch.nn as nn
import torch.nn.functional as F

from models.utils.continual_model import ContinualModel
from utils.args import add_rehearsal_args, ArgumentParser
from utils.buffer import Buffer


class UaGradMix(ContinualModel):
    NAME = 'ua_gradmix'
    COMPATIBILITY = ['class-il', 'domain-il', 'task-il', 'general-continual']

    @staticmethod
    def get_parser(parser) -> ArgumentParser:
        add_rehearsal_args(parser)
        parser.add_argument('--beta_alpha', type=float, default=1.0)
        parser.add_argument('--alpha_g', type=float, default=0.8)
        parser.add_argument('--alpha_u', type=float, default=0.2)
        parser.add_argument('--norm_type', type=str, default='cosine', choices=['cosine', 'minmax'])
        parser.add_argument('--grad_eps', type=float, default=0.0)
        parser.add_argument('--top_k', type=int, default=16)
        parser.add_argument('--mc_dropout_k', type=int, default=0)
        parser.add_argument('--lambda_mix', type=float, default=0.5)
        parser.add_argument('--use_weighting', action='store_true')
        parser.add_argument('--weight_k', type=float, default=5.0)
        parser.add_argument('--weight_tau', type=float, default=0.55)
        parser.add_argument('--warmup_epochs', type=int, default=10)
        return parser

    def __init__(self, backbone, loss, args, transform, dataset=None):
        super(UaGradMix, self).__init__(backbone, loss, args, transform, dataset=dataset)
        self.buffer = Buffer(self.args.buffer_size)

    @torch.no_grad()
    def _fast_last_layer_grads(self, x, y_soft, active_classes):
        self.net.eval()
        out = self.net(x, returnt='both')
        logits = out[0][:, :active_classes]
        feats = out[1]
        probs = F.softmax(logits, dim=-1)
        diff = probs - y_soft
        per_sample_grads = torch.einsum('nc,nd->ncd', diff, feats).reshape(x.shape[0], -1)
        self.net.train()
        return per_sample_grads

    @torch.no_grad()
    def _compute_uncertainty(self, x_mix, active_classes, eps=1e-6):
        if self.args.mc_dropout_k > 0:
            self.net.train()
            probs_list = [F.softmax(self.net(x_mix)[:, :active_classes], dim=-1)
                          for _ in range(self.args.mc_dropout_k)]
            probs_stack = torch.stack(probs_list, dim=0)
            mean_probs = probs_stack.mean(dim=0)
            h_mean = -(mean_probs * torch.log(mean_probs + eps)).sum(dim=-1)
            h_exp = -(probs_stack * torch.log(probs_stack + eps)).sum(dim=-1).mean(dim=0)
            u_raw = torch.clamp(h_mean - h_exp, min=0.0)
        else:
            self.net.eval()
            logits = self.net(x_mix)[:, :active_classes]
            probs = F.softmax(logits, dim=-1)
            u_raw = -(probs * torch.log(probs + eps)).sum(dim=-1)

        max_ent = torch.log(torch.tensor(float(max(active_classes, 2)), device=x_mix.device))
        u_hat = torch.clamp(u_raw / (max_ent + eps), 0.0, 1.0)
        self.net.train()
        return u_hat

    def _select_and_mix(self, x_curr, y_curr, x_buf, y_buf, active_classes, eff_alpha_u, eps=1e-6):
        device = x_curr.device
        num_candidates = x_curr.shape[0]

        y_buf_oh = F.one_hot(y_buf, num_classes=active_classes).float()
        buf_grads = self._fast_last_layer_grads(x_buf, y_buf_oh, active_classes)
        g_buf = buf_grads.mean(dim=0)
        g_buf_norm = torch.norm(g_buf, p=2)

        idx_buf = torch.randint(0, x_buf.shape[0], (num_candidates,), device=device)
        lam = torch.distributions.Beta(self.args.beta_alpha, self.args.beta_alpha).sample((num_candidates, 1)).to(device)
        lam_img = lam.view(-1, 1, 1, 1)

        x_mix = lam_img * x_curr + (1.0 - lam_img) * x_buf[idx_buf]
        y_curr_oh = F.one_hot(y_curr, num_classes=active_classes).float()
        y_mix = lam * y_curr_oh + (1.0 - lam) * y_buf_oh[idx_buf]

        mix_grads = self._fast_last_layer_grads(x_mix, y_mix, active_classes)
        raw_g = torch.mv(mix_grads, g_buf)
        if self.args.norm_type == 'minmax':
            g_hat = (raw_g - raw_g.min()) / (raw_g.max() - raw_g.min() + eps)
        else:
            mix_norms = torch.norm(mix_grads, p=2, dim=-1)
            cos_sim = raw_g / (g_buf_norm * mix_norms + eps)
            g_hat = (cos_sim + 1.0) / 2.0

        u_hat = self._compute_uncertainty(x_mix, active_classes, eps=eps)

        # Batch 內尺度對齊後再融合
        g_norm = (g_hat - g_hat.min()) / (g_hat.max() - g_hat.min() + eps)
        u_norm = (u_hat - u_hat.min()) / (u_hat.max() - u_hat.min() + eps)
        s_ij = self.args.alpha_g * g_norm + eff_alpha_u * u_norm

        valid_mask = raw_g >= -self.args.grad_eps

        if valid_mask.sum() > 0:
            valid_indices = torch.where(valid_mask)[0]
            k_sel = min(self.args.top_k, len(valid_indices))
            _, top_sub_idx = torch.topk(s_ij[valid_indices], k=k_sel)
            sel_idx = valid_indices[top_sub_idx]
        else:
            k_sel = min(self.args.top_k, num_candidates)
            _, sel_idx = torch.topk(s_ij, k=k_sel)

        return x_mix[sel_idx], y_mix[sel_idx], g_hat[sel_idx], u_hat[sel_idx]

    def observe(self, inputs, labels, not_aug_inputs, epoch=None):
        real_batch_size = inputs.shape[0]
        self.opt.zero_grad()

        if self.buffer.is_empty() or self.current_task == 0:
            outputs = self.net(inputs)
            loss = self.loss(outputs, labels)
        else:
            buf_inputs, buf_labels = self.buffer.get_data(
                self.args.minibatch_size, transform=self.transform, device=self.device)

            all_seen_labels = torch.cat((labels, buf_labels))
            active_classes = int(all_seen_labels.max().item()) + 1
            if hasattr(self, 'n_seen_classes') and self.n_seen_classes > active_classes:
                active_classes = self.n_seen_classes

            eff_alpha_u = 0.0 if (epoch is not None and epoch < self.args.warmup_epochs) else self.args.alpha_u

            x_mix, y_mix, g_hat_sel, u_hat_sel = self._select_and_mix(
                inputs, labels, buf_inputs, buf_labels, active_classes, eff_alpha_u
            )

            combined_inputs = torch.cat((inputs, buf_inputs))
            combined_labels = torch.cat((labels, buf_labels))
            outputs = self.net(combined_inputs)
            loss_task = self.loss(outputs, combined_labels)

            mix_logits = self.net(x_mix)[:, :active_classes]
            mix_log_probs = F.log_softmax(mix_logits, dim=-1)
            per_sample_mix_loss = -(y_mix * mix_log_probs).sum(dim=-1)

            if self.args.use_weighting:
                w_g = torch.sigmoid(self.args.weight_k * (g_hat_sel - self.args.weight_tau))
                w_ij = w_g * u_hat_sel if eff_alpha_u > 0 else w_g
                loss_mix = (w_ij * per_sample_mix_loss).sum() / (w_ij.sum() + 1e-6)
            else:
                loss_mix = per_sample_mix_loss.mean()

            loss = loss_task + self.args.lambda_mix * loss_mix

        loss.backward()
        self.opt.step()

        self.buffer.add_data(examples=not_aug_inputs, labels=labels[:real_batch_size])
        return loss.item()
