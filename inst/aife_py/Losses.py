# This file is part of the R package "aifeducation".
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License version 3 as published by
# the Free Software Foundation.
#
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>

import torch


def create_ordinal_weights(targets):
    n_classes = targets.size(1)
    class_idx = torch.argmax(targets, dim=1).detach()
    index_matrix = torch.arange(n_classes, dtype=class_idx.dtype, device=class_idx.device)
    weights = torch.abs(index_matrix.unsqueeze(0) - class_idx.unsqueeze(1))
    return (weights * weights).detach()


class focal_loss(torch.nn.Module):
    def __init__(self, class_weights, gamma, scale_level="nominal"):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.scale_level = scale_level
        self.is_ordinal = scale_level == "ordinal"
        self.cross_entropy = torch.nn.CrossEntropyLoss(reduction="none", weight=self.class_weights)
        self.softmax = torch.nn.Softmax(dim=1)

    def forward(self, prediction, target):
        prob = self.softmax(prediction)
        focal_factor = torch.sum(target * ((1.0 - prob) ** self.gamma), dim=1)
        penality = torch.sum(prob * create_ordinal_weights(target), dim=1) if self.is_ordinal else 0.0
        return focal_factor * self.cross_entropy(prediction, target) + penality


class multi_way_contrastive_loss(torch.nn.Module):
    def __init__(self, alpha: float = 0.2, margin: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.margin = margin

    def forward(self, classes_q, distance_matrix, metric_scale_factor, logits=None):
        K = distance_matrix.shape[1]
        current_margin = metric_scale_factor * self.margin
        c_indikator = torch.nn.functional.one_hot(classes_q.to(torch.int64), num_classes=K)

        l_pull = self.alpha * torch.sum(c_indikator * torch.square(distance_matrix))
        margin_distance = torch.clamp(current_margin - distance_matrix, min=0.0)
        l_push = (1.0 - self.alpha) * torch.sum((1 - c_indikator) * torch.square(margin_distance))
        return (l_pull + l_push) / K


class multi_way_contrastive_loss_fc(torch.nn.Module):
    def __init__(self, alpha=0.2, margin=0.5, class_weights=None, gamma=2, scale_level="nominal"):
        super().__init__()
        self.alpha = alpha
        self.margin = margin
        self.class_weights = class_weights
        self.gamma = gamma
        self.mw_contrastive_loss = multi_way_contrastive_loss(alpha=alpha, margin=margin)
        self.focal_loss = focal_loss(class_weights=class_weights, gamma=gamma, scale_level=scale_level)

    def forward(self, classes_q, distance_matrix, metric_scale_factor, logits):
        loss_mw = self.mw_contrastive_loss(classes_q, distance_matrix, metric_scale_factor)
        target_focal = torch.nn.functional.one_hot(classes_q.long(), num_classes=distance_matrix.size(1))
        loss_fc = self.focal_loss(prediction=logits, target=target_focal.float()).mean()
        return (loss_mw + loss_fc) / 2


class focal_loss_pt(torch.nn.Module):
    def __init__(self, class_weights=None, gamma=2, scale_level="nominal"):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        self.focal_loss = focal_loss(class_weights=class_weights, gamma=gamma, scale_level=scale_level)

    def forward(self, classes_q, distance_matrix, metric_scale_factor, logits):
        target_focal = torch.nn.functional.one_hot(classes_q.long(), num_classes=distance_matrix.size(1))
        return self.focal_loss(prediction=logits, target=target_focal.float()).mean()


class aem_loss(torch.nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.activation = torch.nn.Softmax(dim=1)
        self.eps = eps

    def forward(self, prediction, target):
        n_classes, batch_size = target.shape[1], target.shape[0]
        prob = self.activation(prediction)
        pcm = torch.sum(torch.bmm(target.unsqueeze(2), prob.unsqueeze(1)), dim=0)
        pcm = pcm + torch.eye(n_classes, dtype=pcm.dtype, device=pcm.device) * self.eps

        diag = torch.diag(pcm)
        avg_iota_p = torch.sum(diag / (torch.sum(pcm, dim=0) + torch.sum(pcm, dim=1) - diag)) / n_classes
        loss_val = (1.0 - avg_iota_p) / batch_size
        return loss_val.unsqueeze(0).expand(batch_size)


class aem_loss_pt(torch.nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.aem_loss = aem_loss(eps=eps)

    def forward(self, classes_q, distance_matrix, metric_scale_factor, logits):
        targets = torch.nn.functional.one_hot(classes_q.long(), num_classes=distance_matrix.size(1))
        return self.aem_loss(prediction=logits, target=targets.float()).mean()


# =============================================================================
# Feature Extractor Losses & Statistics (1.1.7)
# =============================================================================


class NormalizedMAELoss(torch.nn.Module):
    """Feature-variance normalized MAE loss supporting sequence padding masks."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def _compute_variance_per_feature(self, targets, mask_expanded, divisor_stat):
        f = targets.size(-1)
        mean_f = (torch.sum(targets * mask_expanded, dim=(0, 1)) / divisor_stat).view(1, 1, f)
        var_f = torch.sum(((targets - mean_f) * mask_expanded) ** 2, dim=(0, 1)) / divisor_stat
        return var_f.view(1, 1, f)

    def forward(self, predictions, targets, mask):
        f = targets.size(-1)
        if mask.dim() == 2:
            mask = mask.unsqueeze(-1)
        mask_expanded = torch.where(mask, 0.0, 1.0).detach()

        num_valid_tokens = torch.sum(mask_expanded)
        divisor_stat = torch.clamp(num_valid_tokens, min=self.eps)
        var_f = self._compute_variance_per_feature(targets, mask_expanded, divisor_stat)

        nmae = torch.abs(predictions - targets) / torch.sqrt(var_f.detach() + self.eps)
        divisor_loss = torch.clamp(num_valid_tokens * f, min=self.eps)
        return torch.sum(nmae * mask_expanded) / divisor_loss


class MaskedFeatureDeCorrelationLoss(torch.nn.Module):
    """Penalizes squared off-diagonal feature correlations across valid tokens."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x, mask):
        b, t, f = x.size()
        if mask.dim() == 2:
            mask = mask.unsqueeze(-1)
        valid_mask = (~mask).float()
        num_valid = valid_mask.sum()

        mean = (x * valid_mask).sum(dim=(0, 1), keepdim=True) / (num_valid + self.eps)
        x_flat = ((x - mean) * valid_mask).reshape(b * t, f)
        cov = torch.matmul(x_flat.t(), x_flat) / (num_valid + self.eps)

        std = torch.sqrt(torch.diagonal(cov) + self.eps)
        corr = cov / (torch.outer(std, std) + self.eps)

        identity = torch.eye(f, device=x.device, dtype=x.dtype)
        off_diag = (corr**2) * (1.0 - identity)
        denom = torch.clamp(torch.tensor(f * (f - 1), device=x.device, dtype=x.dtype), min=1.0)
        return off_diag.sum() / denom


class InfoVAEIndividualKLLoss(torch.nn.Module):
    """Masked Gaussian KL divergence computed in FP32 for AMP stability."""

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=mu.device.type, enabled=False):
            mu_f32 = mu.float()
            logvar_clipped = torch.clamp(logvar.float(), max=10.5)
            kld = -0.5 * torch.sum(1.0 + logvar_clipped - mu_f32**2 - torch.exp(logvar_clipped), dim=-1)

            active_steps = ~mask.squeeze(-1)
            n_valid = active_steps.sum()
            if n_valid == 0:
                return torch.tensor(0.0, device=mu.device, dtype=mu.dtype, requires_grad=True)
            loss_val = (kld * active_steps.to(kld.dtype)).sum() / n_valid
        return loss_val.to(mu.dtype)


class InfoVAEAggregatedMMDLoss(torch.nn.Module):
    """Unbiased multi-scale RBF or cosine MMD loss against standard Gaussian prior."""

    def __init__(self, kernel_type: str = "gaussian", kernel_scales: list[float] | None = None):
        super().__init__()
        self.kernel_type = kernel_type.lower()
        if self.kernel_type not in ("gaussian", "cosine"):
            raise ValueError("kernel_type must be 'gaussian' or 'cosine'.")
        self.kernel_scales = kernel_scales or [
            0.005, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0
        ]

    def _pairwise_sq_dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x, y = x.float(), y.float()
        x_norm = torch.sum(x**2, dim=-1, keepdim=True)
        y_norm = torch.sum(y**2, dim=-1, keepdim=True)
        return torch.clamp(x_norm + y_norm.transpose(-2, -1) - 2.0 * torch.matmul(x, y.transpose(-2, -1)), min=1e-6)

    def _multi_scale_rbf_kernel(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        dist = self._pairwise_sq_dist(x, y)
        base_bw = max(float(x.size(-1)), 1e-6)
        kernel_val = sum(torch.exp(-dist / (base_bw * s)) for s in self.kernel_scales)
        return kernel_val / len(self.kernel_scales)

    def _cosine_kernel(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x, y = x.float(), y.float()
        x_n = x / torch.clamp(torch.norm(x, p=2, dim=-1, keepdim=True), min=1e-6)
        y_n = y / torch.clamp(torch.norm(y, p=2, dim=-1, keepdim=True), min=1e-6)
        return torch.matmul(x_n, y_n.transpose(-2, -1)) + 1.0

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        latent_dim = z.size(-1)
        z_valid = z.reshape(-1, latent_dim)[~mask.flatten()]
        n_samples = z_valid.size(0)
        if n_samples == 0:
            return torch.tensor(0.0, device=z.device, dtype=z.dtype, requires_grad=True)

        prior = torch.randn(n_samples, latent_dim, device=z.device, dtype=z.dtype)
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            kernel_fn = self._multi_scale_rbf_kernel if self.kernel_type == "gaussian" else self._cosine_kernel
            k_zz = kernel_fn(z_valid, z_valid)
            k_pp = kernel_fn(prior, prior)
            k_zp = kernel_fn(z_valid, prior)

            if n_samples > 1:
                denom = n_samples * (n_samples - 1)
                k_zz_mean = (k_zz.sum() - torch.diag(k_zz).sum()) / denom
                k_pp_mean = (k_pp.sum() - torch.diag(k_pp).sum()) / denom
            else:
                k_zz_mean, k_pp_mean = k_zz.mean(), k_pp.mean()
            mmd = torch.clamp(k_zz_mean + k_pp_mean - 2.0 * k_zp.mean(), min=0.0)
        return mmd.to(z.dtype)


class calc_IsoScore(torch.nn.Module):
    """CUDA-graph safe isotropy score (Rudman et al.) for 2D or 3D embedding tensors."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = x.shape[-1]
        n_fixed = float(features)
        x_flat = x.reshape(-1, features)

        valid_mask = (torch.sum(torch.abs(x_flat), dim=1, keepdim=True) != 0).to(x_flat.dtype)
        x_selected = x_flat * valid_mask
        m_valid = torch.sum(valid_mask)
        m_minus_1 = torch.clamp(m_valid - 1.0, min=self.eps)

        x_mean = torch.sum(x_selected, dim=0, keepdim=True) / torch.clamp(m_valid, min=self.eps)
        x_centered = (x_selected - x_mean) * valid_mask

        s_vals = torch.linalg.svdvals(x_centered)
        sigma_raw = (s_vals**2) / m_minus_1
        if sigma_raw.shape[0] < features:
            pad = torch.zeros(features - sigma_raw.shape[0], device=x.device, dtype=x.dtype)
            sigma_d = torch.cat([sigma_raw, pad], dim=0)
        else:
            sigma_d = sigma_raw[:features]

        norm_sigma = torch.linalg.vector_norm(sigma_d)
        is_zero = norm_sigma < self.eps
        safe_norm = torch.where(is_zero, torch.tensor(1.0, device=x.device, dtype=x.dtype), norm_sigma)

        ones_n = torch.ones(features, device=x.device, dtype=x.dtype)
        sqrt_n = torch.sqrt(torch.tensor(n_fixed, device=x.device, dtype=x.dtype))
        sigma_hat = (sqrt_n * sigma_d) / safe_norm

        denom_val = torch.sqrt(2.0 * (n_fixed - sqrt_n))
        denom_delta = torch.where(denom_val > self.eps, denom_val, torch.tensor(1.0, device=x.device, dtype=x.dtype))
        delta_x = torch.linalg.vector_norm(sigma_hat - ones_n) / denom_delta

        phi_x = ((n_fixed - (delta_x**2) * (n_fixed - sqrt_n)) ** 2) / (n_fixed**2)
        denom_iota = torch.clamp(torch.tensor(n_fixed - 1.0, device=x.device, dtype=x.dtype), min=1.0)
        iota_x = (n_fixed * phi_x - 1.0) / denom_iota

        final_score = torch.clamp(
            torch.where(is_zero, torch.tensor(0.0, device=x.device, dtype=x.dtype), iota_x), 0.0, 1.0
        )
        return torch.where(
            torch.tensor(n_fixed <= 1.0, device=x.device),
            torch.tensor(1.0, device=x.device, dtype=x.dtype),
            final_score,
        )


def _align_sequence_for_pairwise(latent_space, target, mask_latent, mask_target):
    """Pool over time when latent and target have different sequence lengths."""
    if latent_space.shape[:2] != target.shape[:2]:
        c_lat = torch.clamp((~mask_latent).float().sum(dim=1, keepdim=True), min=1.0)
        latent_space = ((latent_space * (~mask_latent).float()).sum(dim=1) / c_lat.squeeze(-1)).unsqueeze(1)
        c_tgt = torch.clamp((~mask_target).float().sum(dim=1, keepdim=True), min=1.0)
        target = ((target * (~mask_target).float()).sum(dim=1) / c_tgt.squeeze(-1)).unsqueeze(1)

    b, t, f_lat = latent_space.shape
    n = b * t
    if t == 1:
        valid_flat = torch.ones(n, dtype=torch.bool, device=target.device)
    else:
        valid_flat = (~mask_latent).reshape(n) & (~mask_target).reshape(n)

    pair_mask = valid_flat.unsqueeze(-1) & valid_flat.unsqueeze(-2)
    triu_mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=target.device), diagonal=1)
    final_mask = (pair_mask & triu_mask).float()
    num_pairs = torch.clamp(final_mask.sum(), min=1.0)
    return latent_space.reshape(n, f_lat), target.reshape(n, target.shape[-1]), final_mask, num_pairs


class OriginEuclideanDistanceLoss(torch.nn.Module):
    """Preserves pairwise ratios of Euclidean distances from the origin."""

    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight

    def forward(self, latent_space, target, mask_latent, mask_target):
        lat_flat, tgt_flat, pair_mask, num_pairs = _align_sequence_for_pairwise(
            latent_space, target, mask_latent, mask_target
        )
        dist_orig = torch.sqrt(torch.clamp(torch.sum(tgt_flat**2, dim=-1), min=1e-6))
        dist_lat = torch.sqrt(torch.clamp(torch.sum(lat_flat**2, dim=-1), min=1e-6))
        rel_diff = torch.abs(torch.outer(dist_lat, dist_orig) - torch.outer(dist_orig, dist_lat))
        return self.weight * (torch.sum(rel_diff * pair_mask) / num_pairs).squeeze()


class PairwiseCosineDistanceLoss(torch.nn.Module):
    """Preserves pairwise cosine distances between original and compressed embeddings."""

    def __init__(self, weight: float = 1.0, eps: float = 1e-8):
        super().__init__()
        self.weight = weight
        self.eps = eps

    def _pairwise_cosine(self, x: torch.Tensor) -> torch.Tensor:
        x_n = x / torch.clamp(torch.norm(x, p=2, dim=-1, keepdim=True), min=self.eps)
        return 1.0 - torch.matmul(x_n, x_n.t())

    def forward(self, latent_space, target, mask_latent, mask_target):
        lat_flat, tgt_flat, pair_mask, num_pairs = _align_sequence_for_pairwise(
            latent_space, target, mask_latent, mask_target
        )
        diff = torch.abs(self._pairwise_cosine(tgt_flat) - self._pairwise_cosine(lat_flat))
        return self.weight * (torch.sum(diff * pair_mask) / num_pairs)


class LatentScaleRegularizationLoss(torch.nn.Module):
    """Regularizes mean Euclidean norm of valid latent tokens toward target_scale."""

    def __init__(self, weight: float = 0.1, target_scale: float = 0.5):
        super().__init__()
        self.weight = weight
        self.target_scale = target_scale

    def forward(self, latent_space: torch.Tensor, mask_latent: torch.Tensor) -> torch.Tensor:
        cur_mask = mask_latent.squeeze(-1) if mask_latent.dim() == 3 else mask_latent
        valid_w = (~cur_mask).float()
        num_tokens = torch.clamp(valid_w.sum(), min=1.0)
        norms = torch.sqrt(torch.clamp(torch.sum(latent_space**2, dim=-1), min=1e-6))
        mean_norm = (norms * valid_w).sum() / num_tokens
        return self.weight * ((mean_norm - self.target_scale) ** 2)


class feature_extractor_loss(torch.nn.Module):
    """Composite loss for TEFeatureExtractor returning (total_loss, 7-element diagnostics)."""

    def __init__(self, pad_value, loss_type, alpha, p_lambda, features_in):
        super().__init__()
        self.mae_loss = NormalizedMAELoss(eps=1e-8)
        self.p_lambda = p_lambda
        self.alpha = alpha
        self.loss_type = loss_type

        if loss_type == "InfoVAELoss":
            self.kld = InfoVAEIndividualKLLoss()
            self.mmd = InfoVAEAggregatedMMDLoss(kernel_type="gaussian")
        elif loss_type == "MagnitudeDegreeLoss":
            self.euclidean = OriginEuclideanDistanceLoss(weight=1.0)
            self.cosine = PairwiseCosineDistanceLoss()
            self.mean_euc = LatentScaleRegularizationLoss(weight=1.0, target_scale=1.0)
        elif loss_type == "NMAELoss":
            pass
        elif loss_type == "NMAEDeCorLoss":
            self.decorrelation = MaskedFeatureDeCorrelationLoss()
        else:
            raise ValueError(f"Unknown feature extractor loss type: {loss_type!r}")

    def forward(self, input, target, latent_space, mu, log_var, mask, mask_latent, beta=1.0):
        loss_mae = self.mae_loss(input, target, mask)
        zero = torch.tensor(0.0, device=loss_mae.device, dtype=loss_mae.dtype)

        if self.loss_type == "InfoVAELoss":
            loss_kld = self.kld(mu, log_var, mask_latent)
            loss_mmd = self.mmd(latent_space, mask_latent)
            loss = loss_mae + ((1.0 - self.alpha) * loss_kld + (self.alpha + self.p_lambda - 1.0) * loss_mmd)
            diag = [loss_mae.detach(), loss_kld.detach(), loss_mmd.detach(), zero, zero, zero, zero]
        elif self.loss_type == "NMAELoss":
            loss = loss_mae
            diag = [loss_mae.detach(), zero, zero, zero, zero, zero, zero]
        elif self.loss_type == "NMAEDeCorLoss":
            loss_decor = self.decorrelation(latent_space, mask_latent)
            loss = loss_mae + loss_decor
            diag = [loss_mae.detach(), zero, zero, zero, zero, zero, loss_decor.detach()]
        else:
            loss_mag = self.euclidean(latent_space, target, mask_latent, mask)
            loss_cos = self.cosine(latent_space, target, mask_latent, mask)
            loss_scale = self.mean_euc(latent_space, mask_latent)
            loss = loss_mae + self.p_lambda * ((1.0 - self.alpha) * loss_mag + self.alpha * loss_cos + loss_scale)
            diag = [loss_mae.detach(), zero, zero, loss_mag.detach(), loss_cos.detach(), loss_scale.detach(), zero]
        return loss, diag


def get_loss_cls_fct(name: str, class_weights: torch.Tensor):
    if name == "CrossEntropyLoss":
        return torch.nn.CrossEntropyLoss(reduction="none", weight=class_weights)
    elif name == "FocalLoss":
        return focal_loss(gamma=2, class_weights=class_weights, scale_level="nominal")
    elif name == "FocalLossOrdinal":
        return focal_loss(gamma=2, class_weights=class_weights, scale_level="ordinal")
    elif name == "AEMLoss":
        return aem_loss(eps=1e-6)
    elif name == "None":
        return None
    raise ValueError(f"Unknown loss class name: {name!r}")


def get_loss_cls_pt_fct(name: str, margin: float | None = None, alpha: float | None = None):
    if name == "FocalLoss":
        return focal_loss_pt(class_weights=None, gamma=2, scale_level="nominal")
    elif name == "FocalLossOrdinal":
        return focal_loss_pt(class_weights=None, gamma=2, scale_level="ordinal")
    elif name == "AEMLoss":
        return aem_loss_pt(eps=1e-6)
    elif name == "None":
        return None

    if alpha is None or margin is None:
        raise ValueError(
            "margin and alpha cannot be None in case of MultiWayContrastiveLoss, "
            "MultiWayContrastiveLossFC or MultiWayContrastiveLossFCOrdinal."
        )

    if name == "MultiWayContrastiveLoss":
        return multi_way_contrastive_loss(alpha=alpha, margin=margin)
    elif name == "MultiWayContrastiveLossFC":
        return multi_way_contrastive_loss_fc(alpha=alpha, margin=margin, scale_level="nominal")
    elif name == "MultiWayContrastiveLossFCOrdinal":
        return multi_way_contrastive_loss_fc(alpha=alpha, margin=margin, scale_level="ordinal")
    raise ValueError(f"Unknown loss class name: {name!r}")
