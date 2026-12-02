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

import math
import types

import torch

from .Activations import get_act_fct
from .CLSUtils import save_config, write_config_to_json
from .Layers import layer_fourier_transformation
from .Normalizers import get_layer_normalization


def _resolve_num_heads(embed_dim: int, requested_heads: int) -> int:
    """Return the largest divisor of embed_dim <= requested_heads (>= 1)."""
    for h in range(max(1, int(requested_heads)), 0, -1):
        if embed_dim % h == 0:
            return h
    return 1


class layer_switch_pad_values(torch.nn.Module):
    """Replace padded elements indicated by mask with a new pad value."""

    def __init__(self, pad_value_old, pad_value_new):
        super().__init__()
        self.register_buffer(
            "pad_value_old",
            pad_value_old.detach().clone().float()
            if isinstance(pad_value_old, torch.Tensor)
            else torch.tensor(pad_value_old, dtype=torch.float),
        )
        self.register_buffer(
            "pad_value_new",
            pad_value_new.detach().clone().float()
            if isinstance(pad_value_new, torch.Tensor)
            else torch.tensor(pad_value_new, dtype=torch.float),
        )

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.all(x == self.pad_value_old, dim=2, keepdim=True)
        return torch.where(condition=mask, input=self.pad_value_new, other=x)


class DenseAutoencoder_with_Mask_PT(torch.nn.Module):
    """Masked Dense/Conv Autoencoder and Variational Autoencoder for text embeddings."""

    def __init__(
        self,
        features_in,
        features_out,
        times,
        vae,
        add_residual,
        encoder_dropout,
        encoder_attention,
        encoder_attention_heads,
        decoder_dropout,
        decoder_share_weights,
        decoder_linear,
        noise_factor,
        fe_type,
        fe_normalization,
        fe_act_fct,
        pad_value,
        orthogonal_method,
        te_n_layers=3,
    ):
        super().__init__()
        # Persist constructor config for ModelTrainerManager / DDP serialization
        self.config = save_config(locals())
        self.save_config = types.MethodType(write_config_to_json, self)

        self.features_in = int(features_in)
        self.times = int(times)
        self.features_out = int(features_out)
        self.noise_factor = float(noise_factor)
        self.n_layers = int(te_n_layers)
        self.decoder_share_weights = bool(decoder_share_weights)
        self.is_vae = bool(vae)
        self.static_residual = True
        self.add_residual = bool(add_residual)

        self.encoder_attention = encoder_attention
        self.encoder_attention_heads = int(encoder_attention_heads)
        self.has_attention = encoder_attention != "None"
        self.attention_req_mask = encoder_attention == "MultiHead"

        self.register_buffer(
            "pad_value",
            pad_value.clone().float()
            if isinstance(pad_value, torch.Tensor)
            else torch.tensor(pad_value, dtype=torch.float),
        )

        self.fe_type = fe_type
        self.is_conv = fe_type == "Conv"
        if fe_type not in ("Dense", "Conv"):
            raise ValueError(f"Unsupported fe_type: {fe_type!r}")

        # Interpolate layer feature dimensions from features_in to features_out
        diff = self.features_in - self.features_out
        dims = [
            math.ceil(self.features_in - diff * (i / self.n_layers))
            for i in range(self.n_layers + 1)
        ]

        # Compute sequence lengths and right-padding per layer (guaranteed <= self.times)
        if self.is_conv:
            self.seq_len = [self.times]
            self.padding = []
            min_len = 1 if self.times <= 1 else 2
            for i in range(self.n_layers):
                t_in = self.seq_len[i]
                t_out = max(min_len, math.ceil(t_in / 2))
                self.padding.append(2 * t_out - t_in)
                self.seq_len.append(t_out)
        else:
            self.seq_len = [self.times] * (self.n_layers + 1)
            self.padding = [0] * self.n_layers

        # Latent bottleneck projections
        if self.is_vae:
            self.mu_layer = torch.nn.Linear(self.features_out, self.features_out, bias=True)
            self.sd_layer = torch.nn.Linear(self.features_out, self.features_out, bias=True)
            torch.nn.init.orthogonal_(self.mu_layer.weight)
            torch.nn.init.orthogonal_(self.sd_layer.weight)
        else:
            self.final_dense = torch.nn.Linear(self.features_out, self.features_out, bias=True)
            torch.nn.init.orthogonal_(self.final_dense.weight)

        self.decoder_head = torch.nn.Linear(self.features_in, self.features_in, bias=True)

        self.encoder_layers = torch.nn.ModuleList()
        self.encoder_lns = torch.nn.ModuleList()
        self.attention = torch.nn.ModuleList()
        self.residual_connections = torch.nn.ModuleList()

        self.decoder_params = torch.nn.ParameterList()
        self.decoder_params_res = torch.nn.ParameterList()
        self.decoder_biases = torch.nn.ParameterList()
        self.decoder_lns = torch.nn.ModuleList()

        self.activation_encoder = torch.nn.ModuleList()
        self.activation_decoder = torch.nn.ModuleList()
        self.dropout_encoder = torch.nn.ModuleList()
        self.dropout_decoder = torch.nn.ModuleList()

        self.is_SwiGLU_encoder = fe_act_fct == "SwiGLU"
        self.is_SwiGLU_decoder = (not decoder_linear) and (fe_act_fct == "SwiGLU")

        for i in range(self.n_layers):
            in_d, out_d = dims[i], dims[i + 1]

            if self.is_conv:
                layer = torch.nn.Conv1d(in_d, out_d, kernel_size=2, stride=2, padding=0, bias=True)
            else:
                layer = torch.nn.Linear(in_d, out_d, bias=True)
            torch.nn.init.orthogonal_(layer.weight)
            if orthogonal_method != "None" and not self.is_conv:
                torch.nn.utils.parametrizations.orthogonal(
                    module=layer, name="weight", orthogonal_map=orthogonal_method
                )
            self.encoder_layers.append(layer)

            if self.encoder_attention == "MultiHead":
                eff_heads = _resolve_num_heads(out_d, self.encoder_attention_heads)
                self.attention.append(
                    torch.nn.MultiheadAttention(
                        embed_dim=out_d, num_heads=eff_heads, dropout=0.0, bias=True, batch_first=True
                    )
                )
            elif self.encoder_attention == "Fourier":
                self.attention.append(layer_fourier_transformation())

            if not self.decoder_share_weights:
                dec_w = torch.nn.Parameter(torch.empty_like(layer.weight))
                torch.nn.init.orthogonal_(dec_w)
                self.decoder_params.append(dec_w)

            if self.add_residual:
                if self.is_conv:
                    res = torch.nn.Conv1d(in_d, out_d, kernel_size=2, stride=2, padding=0, bias=False)
                else:
                    res = torch.nn.Linear(in_d, out_d, bias=False)
                torch.nn.init.orthogonal_(res.weight)
                if self.static_residual:
                    for p in res.parameters():
                        p.requires_grad = False
                self.residual_connections.append(res)

                if not self.decoder_share_weights:
                    dec_res_w = torch.nn.Parameter(
                        res.weight.detach().clone(), requires_grad=not self.static_residual
                    )
                    self.decoder_params_res.append(dec_res_w)

            self.decoder_biases.append(torch.nn.Parameter(torch.zeros(in_d)))

            self.encoder_lns.append(
                get_layer_normalization(
                    name=fe_normalization, times=self.seq_len[i], features=in_d, pad_value=0.0, eps=1e-6
                )
            )
            self.decoder_lns.append(
                get_layer_normalization(
                    name=fe_normalization, times=self.seq_len[i + 1], features=out_d, pad_value=0.0, eps=1e-6
                )
            )

            self.activation_encoder.append(get_act_fct(name=fe_act_fct, input_dim=in_d, output_dim=out_d))
            if decoder_linear:
                self.activation_decoder.append(get_act_fct(name="None"))
            else:
                self.activation_decoder.append(get_act_fct(name=fe_act_fct, input_dim=out_d, output_dim=in_d))

            if i < self.n_layers - 1:
                self.dropout_encoder.append(torch.nn.Dropout(p=encoder_dropout))
                self.dropout_decoder.append(torch.nn.Dropout(p=decoder_dropout))
            else:
                self.dropout_encoder.append(torch.nn.Identity())
                self.dropout_decoder.append(torch.nn.Identity())

    def forward(self, x, encoder_mode=False):
        mask = self.get_mask(x)
        x = x * ~mask
        mask_latent = mask[:, : self.seq_len[-1], :]

        hidden_states = self.encoder(x, mask)
        if encoder_mode:
            latent_space = self.mu_layer(hidden_states) if self.is_vae else self.final_dense(hidden_states)
            return self.add_pad_value(latent_space, mask_latent)

        if self.is_vae:
            mu = self.mu_layer(hidden_states)
            log_var = self.sd_layer(hidden_states)
            std = torch.exp(0.5 * torch.clamp(log_var, max=10.5))
            latent_space = (mu + torch.randn_like(std) * std) * ~mask_latent
        else:
            latent_space = self.final_dense(hidden_states) * ~mask_latent
            mu = torch.zeros_like(latent_space)
            log_var = torch.zeros_like(latent_space)

        latent_padded = self.add_pad_value(latent_space, mask_latent)
        target = self.decoder(output_mask=mask, y=latent_space)
        target = self.add_pad_value(target, mask)
        return target, latent_padded, mu, log_var, mask, mask_latent

    def encoder(self, x, mask):
        y = ~mask * (x + self.add_noise(x)) if self.training else x

        for idx, layer in enumerate(self.encoder_layers):
            y_start = y
            in_mask = mask[:, : self.seq_len[idx], :].squeeze(2)
            out_mask_3d = mask[:, : self.seq_len[idx + 1], :]

            y, _ = self.encoder_lns[idx](y, in_mask)
            if self.is_conv:
                if self.padding[idx] > 0:
                    y = torch.nn.functional.pad(y, pad=(0, 0, 0, self.padding[idx]), mode="constant", value=0.0)
                y = layer(y.permute(0, 2, 1)).permute(0, 2, 1)
            else:
                y = layer(y)

            y = self.activation_encoder[idx](y, y_start) if self.is_SwiGLU_encoder else self.activation_encoder[idx](y)

            if self.has_attention:
                if self.attention_req_mask:
                    attn_out = self.attention[idx](
                        query=y, key=y, value=y, key_padding_mask=out_mask_3d.squeeze(2)
                    )[0]
                    y = y + attn_out
                else:
                    y = y + self.attention[idx](y)

            y = self.dropout_encoder[idx](y)

            if self.add_residual:
                if self.is_conv:
                    y_res_in = (
                        torch.nn.functional.pad(y_start, pad=(0, 0, 0, self.padding[idx]), mode="constant", value=0.0)
                        if self.padding[idx] > 0
                        else y_start
                    )
                    res = self.residual_connections[idx](y_res_in.permute(0, 2, 1)).permute(0, 2, 1)
                else:
                    res = self.residual_connections[idx](y_start)
                y = y + res

            y = y * ~out_mask_3d
        return y

    def decoder(self, output_mask, y):
        # Traverse layers in reverse order
        for rev_idx in range(self.n_layers):
            enc_idx = self.n_layers - 1 - rev_idx
            layer = self.encoder_layers[enc_idx]
            b_dec = self.decoder_biases[enc_idx]
            t_in = self.seq_len[enc_idx + 1]
            t_out = self.seq_len[enc_idx]

            w = layer.weight if self.decoder_share_weights else self.decoder_params[enc_idx]
            y_start = y
            in_mask = output_mask[:, :t_in, :].squeeze(2)
            out_mask_3d = output_mask[:, :t_out, :]

            y, _ = self.decoder_lns[enc_idx](y, in_mask)
            if self.is_conv:
                y = torch.nn.functional.conv_transpose1d(
                    y.permute(0, 2, 1), weight=w, bias=b_dec, stride=2, padding=0, output_padding=0
                ).permute(0, 2, 1)
                y = y[:, :t_out, :]
            else:
                y = torch.nn.functional.linear(y, weight=w.t(), bias=b_dec)

            y = (
                self.activation_decoder[enc_idx](y, y_start)
                if self.is_SwiGLU_decoder
                else self.activation_decoder[enc_idx](y)
            )
            y = self.dropout_decoder[enc_idx](y)

            if self.add_residual:
                rw = (
                    self.residual_connections[enc_idx].weight
                    if self.decoder_share_weights
                    else self.decoder_params_res[enc_idx]
                )
                if self.is_conv:
                    res = torch.nn.functional.conv_transpose1d(
                        y_start.permute(0, 2, 1), weight=rw, stride=2, padding=0, output_padding=0
                    ).permute(0, 2, 1)[:, :t_out, :]
                else:
                    res = torch.nn.functional.linear(y_start, weight=rw.t())
                y = y + res

            y = y * ~out_mask_3d

        y = self.decoder_head(y[:, : self.times, :])
        return y * ~output_mask

    def get_mask(self, x):
        return torch.all(x == self.pad_value, dim=2, keepdim=True).detach()

    def add_noise(self, x):
        return (self.noise_factor * torch.rand(size=x.size(), device=x.device, dtype=x.dtype)).detach()

    def add_pad_value(self, x, mask):
        return torch.where(condition=mask, input=self.pad_value, other=x)

    def times_out(self):
        return int(min(self.seq_len))


@torch.inference_mode()
def TeFeatureExtractorBatchExtract(model, dataset, batch_size):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float
    model.to(device, dtype=dtype)
    model.eval()

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    chunks = [
        model(batch["input"].to(device, dtype=dtype), encoder_mode=True).to("cpu")
        for batch in loader
    ]
    return torch.cat(chunks, dim=0)
