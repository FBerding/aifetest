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
import torch.nn as nn
from torch.autograd import Function
import numpy as np
import math
import safetensors

from .CLSUtils import get_SeqLen_from_mask, get_FeatureMask_from_mask

class GlobalNormWithMask(nn.Module):
    """Global normalization across batch, time, and features with masking and Bessel correction."""

    def __init__(self, times, features, momentum=0.1, eps=1e-5, pad_value=0.0):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))
        self.register_buffer("running_mean", torch.zeros(1))
        self.register_buffer("running_var", torch.ones(1))
        self.weight = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x, mask_times=None):
        f = x.size(-1)
        if mask_times is None:
            mask_times = torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device)
        valid_mask = ~mask_times.unsqueeze(-1)

        if self.training:
            # Count valid scalar elements and avoid division by zero
            num_valid = torch.clamp(valid_mask.sum() * f, min=1.0)
            x_masked = x * valid_mask
            mean = x_masked.sum() / num_valid
            var_biased = (((x - mean) * valid_mask) ** 2).sum() / num_valid
            # Apply Bessel correction N / max(1, N - 1)
            bessel = num_valid / torch.clamp(num_valid - 1.0, min=1.0)
            var = var_biased * bessel

            self.running_mean.copy_(self.running_mean + self.momentum * (mean.detach() - self.running_mean))
            self.running_var.copy_(self.running_var + self.momentum * (var.detach() - self.running_var))
        else:
            mean = self.running_mean
            var = self.running_var

        x_norm = ((x - mean) / torch.sqrt(var + self.eps)) * self.weight + self.bias
        x_final = torch.where(valid_mask, x_norm, self.pad_value)
        return x_final, mask_times



#LayerNorm_with_Mask------------------------------------------------------------
#Layer generating the Layer Norm for sequential data.
# Returns a list with the following tensors
# * Input tensor
# * Sequence length of the tensors shape (Batch)
# * mask_times Mask on the level of complete sequences shape (Batch, Times)
# * mask_features Mask on the level of single features shape (Bath, Times, Features)
# True indicates that the sequence or feature is padded. If True these values should not be part 
# of further computations
# Layer Norm is applied to the last dimensio as described in the paper
# Layer Normalization in equation 4.
class identity_layer(nn.Module):
    def __init__(self, pad_value=None, apply_masking=True):
        super().__init__()
        if pad_value is not None:
          if isinstance(pad_value, torch.Tensor):
              self.register_buffer("pad_value", pad_value.clone().float())
          else:
              self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))
        else:
            self.register_buffer("pad_value", torch.tensor(0.0, dtype=torch.float))
            
        self.apply_masking = apply_masking

    def forward(self, x, mask_times=None):
        if not self.apply_masking:
            return x, mask_times
        else:
          if mask_times is None:
              mask_times = torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device)      
          mask_features = mask_times.unsqueeze(-1)
          y = torch.where(mask_features, self.pad_value, x)
          return y, mask_times

class LayerNorm_with_Mask(nn.Module):
    def __init__(self, times, features, pad_value, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.times = times
        self.features = features
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))
        self.gamma = nn.Parameter(torch.ones(1, self.features))
        self.beta = nn.Parameter(torch.zeros(1, self.features))

    def forward(self, x, mask_times=None):
        if mask_times is None:
            mask_times = torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device)      
        mask_features = mask_times.unsqueeze(-1)
        x_zeros = torch.where(mask_features, 0.0, x)
        mean = torch.sum(x_zeros, dim=-1, keepdim=True) / self.features
        var = torch.sum(torch.square(x_zeros - mean), dim=-1, keepdim=True) / self.features
        var = torch.sqrt(var + self.eps)
        normalized = self.gamma * (x_zeros - mean) / var + self.beta
        normalized = torch.where(mask_features, self.pad_value, normalized)
        return normalized, mask_times

# BatchNorm_with_Mask------------------------------------------------------------
# Layer generating the Batch Norm for sequential data.
# Returns a list with the following tensors
# * Input and output tensor (Batch, Times, Features) or (Batch, Features)
# * Sequence length of the tensors shape (Batch)
# * mask_times Mask on the level of complete sequences shape (Batch, Times)
# * mask_features Mask on the level of single features shape (Bath, Times, Features)
# True indicates that the sequence or feature is padded. If True these values should not be part
# of further computations
class BatchNorm_with_Mask(torch.nn.Module):
    def __init__(
        self,
        features: int,
        pad_value: torch.LongTensor | int,
        eps: float = 1e-5,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.eps = eps
        self.alpha = alpha
        self.features = features
        
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value",pad_value.detach().clone().float())
        else:
            self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))

        self.gamma = torch.nn.Parameter(torch.ones(1, 1, self.features))
        self.beta = torch.nn.Parameter(torch.zeros(1, 1, self.features))
        self.register_buffer("running_mean",torch.zeros((1, 1, self.features)))
        self.register_buffer("running_variance",torch.ones((1, 1, self.features)))

    def forward(
        self,
        x: torch.FloatTensor,  # (B, F) | (B, T, F)
        mask_times: torch.BoolTensor = None,
    ) -> tuple:
        # Ensure Format (Batch,Times,Features)
        if x.dim() == 2:
            x_reshaped = torch.unsqueeze(x, dim=1)
            if mask_times is None:
                mask_times = torch.zeros(
                    (x.size(0), 1), dtype=torch.bool, device=x.device
                )
        else:
            x_reshaped = x
            if mask_times is None:
                mask_times = torch.zeros(
                    (x.size(0), x.size(1)), dtype=torch.bool, device=x.device
                )
        B, T, F = x_reshaped.shape
        mask_features = get_FeatureMask_from_mask(mask_times, self.features)
        x_reshaped = (~mask_features) * x_reshaped
        gamma_expanded = self.gamma.expand(B, T, F)
        beta_expanded = self.beta.expand(B, T, F)

        if self.training == True:
            # calc batch mean and variance
            # (F_out), (F_out), B * T
            batch_mean, batch_variance, n_elements = self.calc_batch_statistics(
                x_reshaped, mask_times
            )
            # Update running mean and variance
            tmp_running_mean = (
                1 - self.alpha
            ) * self.running_mean + self.alpha * torch.unsqueeze(
                torch.unsqueeze(batch_mean.detach(), dim=0), dim=0
            )  # (1, 1, F_out)
            self.running_mean.copy_(tmp_running_mean)
            
            tmp_running_variance =  (
                1 - self.alpha
            ) * self.running_variance + self.alpha * (
                n_elements / (n_elements - 1)
            ) * torch.unsqueeze(
                torch.unsqueeze(batch_variance.detach(), dim=0), dim=0
            )  # (1, 1, F_out)
            self.running_variance.copy_(tmp_running_variance)
            # Normalize Scale and shift
            # self.eps in torch.sqrt is necessary for numeric stability
            y = (
                gamma_expanded
                * (x_reshaped - batch_mean)
                / (torch.sqrt(batch_variance + self.eps) + self.eps)
                + beta_expanded
            )  # (B, T, F)
        else:
            # Normalize Scale and shift
            y = (
                gamma_expanded
                * (x_reshaped - self.running_mean)
                / (torch.sqrt(self.running_variance) + self.eps)
                + beta_expanded
            )
        # Insert padding values
        # (B, T, F)
        normalized = torch.where(mask_features, self.pad_value,y)
        if x.dim() == 2:
            normalized = torch.squeeze(normalized, dim=1)  # (B, F)
        # Return results
        return normalized, mask_times  # (B, F) | (B, T, F); (B, T)

    def calc_batch_statistics(
        self,
        x: torch.FloatTensor,  # (B, T, F)
        mask_times: torch.BoolTensor,  # (B, T)
    ) -> tuple:
        # Transfrom to shape (Batch*Times,Feature)
        if x.dim() == 3:
            B, T, F = x.shape
            x_stacked = torch.reshape(x, shape=(B * T, F))
            mask_stacked = torch.reshape(
                mask_times, shape=(mask_times.size(0) * mask_times.size(1), 1)
            )  # (B * T, 1)
            mask_stacked = torch.squeeze(mask_stacked, dim=1)  # (B * T)
        else:
            x_stacked = x
            mask_stacked = mask_times
        
        # Select only the rows that are not masked
        n_elements=torch.sum(~mask_stacked).detach()
        # Calc meand and variance only if at least two rows exist
        #Work around to avoid if else statment depending on data flow
        elements_sufficent=(n_elements > 2)
        tmp_elements=n_elements*elements_sufficent+2*(~elements_sufficent)
        
        #Create Feature mask
        mask_features_stacked=torch.unsqueeze(mask_stacked,dim=1)
        mask_features_stacked=mask_features_stacked.expand((x_stacked.size(0),x_stacked.size(1)))
        mask_features_stacked=mask_features_stacked.detach()
        #Set masked item to 0
        x_prepared=(~mask_features_stacked)*x_stacked
        #Mean
        batch_mean = torch.sum(x_prepared,dim=0)/tmp_elements # (F_out)
        #Variance
        tmp_batch_mean=torch.unsqueeze(batch_mean,dim=0)
        tmp_batch_mean=tmp_batch_mean.expand((x_stacked.size(0),x_stacked.size(1)))
        batch_variance = torch.pow(x_stacked-tmp_batch_mean,exponent=2)*(~mask_features_stacked)
        batch_variance = torch.sum(batch_variance,dim=0)/tmp_elements
        batch_variance = torch.clamp(batch_variance, min=self.eps, max=None) # (F_out)
        
        batch_mean=batch_mean*elements_sufficent-torch.ones((batch_mean.size()),device=batch_mean.device)*(~elements_sufficent)
        batch_variance = batch_variance*elements_sufficent-torch.ones((batch_variance.size()),device=batch_variance.device)*(~elements_sufficent)
        
        #n_elements = x_sub.size(0)  # B * T
        return batch_mean, batch_variance, n_elements  # (F_out), (F_out), B * T


#RMSNorm with mask--------------------------------------------------------------
class RMSNorm_with_Mask(nn.Module):
    def __init__(
        self,
        features: int,
        pad_value: torch.Tensor | int,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.features = features
        self.gamma = torch.nn.Parameter(torch.ones(1, features))
        if isinstance(pad_value, torch.Tensor):
            self.register_buffer("pad_value", pad_value.clone().float())
        else:
            self.register_buffer("pad_value", torch.tensor(pad_value, dtype=torch.float))

    def forward(
        self,
        x: torch.Tensor,        # (B, F) oder (B, T, F)
        mask_times: torch.Tensor = None,  # (B,) oder (B, T)
    ) -> tuple:
        if mask_times is None:
            mask_times = torch.zeros(x.shape[:-1], dtype=torch.bool, device=x.device)
        mask_features = mask_times.unsqueeze(-1)
        x_zeros = torch.where(mask_features, 0.0, x)
        rms = torch.sum(torch.square(x_zeros), dim=-1, keepdim=True) / self.features
        rms = torch.sqrt(rms + self.eps)
        x_norm = (x_zeros / rms) * self.gamma
        x_norm = torch.where(mask_features, self.pad_value, x_norm)
        return x_norm, mask_times

# PowerNorm with mask-----------------------------------------------------------
class PowerNormFunction(Function):
    @staticmethod
    def forward(ctx, X, gamma, beta, running_psi, nu, alpha, eps, training):
        if training:
            psi_B2 = (X**2).mean(dim=0).detach()  # mini-batch statistics
            running_psi.mul_(alpha).add_((1 - alpha) * psi_B2)
            psi = torch.sqrt(psi_B2 + eps)  # running statistics
        else:
            psi = torch.sqrt(running_psi + eps)  # running statistics

        X_hat = X / psi  # normalize
        Y = gamma * X_hat + beta  # scale and shift

        # save for backward
        ctx.save_for_backward(X_hat, psi, gamma)
        ctx.nu = nu
        ctx.alpha = alpha
        ctx.training = training

        return Y

    @staticmethod
    def backward(ctx, dL_dY):
        X_hat, psi, gamma = ctx.saved_tensors
        nu = ctx.nu
        alpha = ctx.alpha
        training = ctx.training

        dL_dX_hat = dL_dY * gamma  # intermediate gradient

        if training:
            # expectation over batch
            Gamma = (X_hat**2).mean(dim=0).detach()
            Lambda = (X_hat * dL_dX_hat).mean(dim=0).detach()

            # EMA (Exponential Moving Average) update of nu
            nu.mul_((1 - (1 - alpha) * Gamma)).add_((1 - alpha) * Lambda)

            correction = nu
        else:
            correction = 0.0

        dL_dX = (dL_dX_hat - X_hat * correction) / psi  # gradient x

        # gradients of params
        dL_dgamma = (dL_dY * X_hat).sum(dim=0)
        dL_dbeta = dL_dY.sum(dim=0)

        return dL_dX, dL_dgamma, dL_dbeta, None, None, None, None, None


class PowerNorm_with_Mask(nn.Module):
    def __init__(
        self,
        features: int,
        pad_value: torch.LongTensor = -100,
        alpha: float = 0.9,
        eps: float = 1e-6,
    ):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))

        self.register_buffer("running_psi",torch.ones(features))
        self.register_buffer("nu",torch.zeros(features))

        self.alpha = alpha
        self.eps = eps

        if isinstance(pad_value, torch.Tensor):
            #self.pad_value = pad_value.detach().float()
            self.register_buffer("pad_value",pad_value.clone().float())
        else:
            #self.pad_value = torch.tensor(pad_value,dtype=torch.float)
            self.register_buffer("pad_value",torch.tensor(pad_value,dtype=torch.float))

    def forward(
        self,
        x: torch.FloatTensor,
        mask_times: torch.BoolTensor = None,
    ) -> tuple:
        """
        x: (B, t, d) or (B, d)
        """

        if mask_times is None:
            mask_features = None
        else:
            mask_features = mask_features = get_FeatureMask_from_mask(
                mask_times, self.gamma.size(0)
            )

        if mask_features is not None:
            # Set padding value to zero
            x = torch.where(mask_features, 1e-6,x)

        orig_shape = x.shape
        if x.dim() == 3:
            # combine batch and time to normalize by last dimension
            b, t, d = x.shape
            x = x.view(-1, d)

        x_norm = PowerNormFunction.apply(
            x,
            self.gamma,
            self.beta,
            self.running_psi,
            self.nu,
            self.alpha,
            self.eps,
            self.training,
        )

        if len(orig_shape) == 3:
            # return to the original shape
            x_norm = x_norm.view(orig_shape)

        if mask_features is not None:
            # Insert padding values
            x_norm = torch.where(
                condition=mask_features, input=self.pad_value, other=x_norm
            )

        return x_norm, mask_times


def get_layer_normalization(name, times, features, pad_value, eps=1e-6):
    if name == "LayerNorm":
        return LayerNorm_with_Mask(times=times, features=features, pad_value=pad_value, eps=eps)
    elif name == "BatchNorm":
        return BatchNorm_with_Mask(features=features, pad_value=pad_value, eps=eps, alpha=0.1)
    elif name == "RMSNorm":
        return RMSNorm_with_Mask(features=features, pad_value=pad_value, eps=eps)
    elif name == "PowerNorm":
        return PowerNorm_with_Mask(features=features, pad_value=pad_value, eps=eps, alpha=0.9)
    elif name == "GlobalNorm":
        return GlobalNormWithMask(times=times, features=features, pad_value=pad_value, eps=eps)
    elif name == "None":
        return identity_layer(pad_value=pad_value, apply_masking=True)
    else:
        raise ValueError(f"Unknown normalization type: {name!r}")
