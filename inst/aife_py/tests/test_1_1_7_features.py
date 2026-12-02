"""Unit tests for integrated v1.1.7 Python features (autoencoder, losses, normalizers, scheduler, patience)."""

import sys
from pathlib import Path

import pytest
import torch

# Ensure inst/ is on sys.path for direct pytest invocation
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from aife_py.Autoencoder import DenseAutoencoder_with_Mask_PT
from aife_py.CLSConfigs import TEFeatureExtractorTrainConfig
from aife_py.CLSModelTrainers import TEFEModelWithLoss, TEFeatureExtractorTrainer
from aife_py.Losses import calc_IsoScore, feature_extractor_loss
from aife_py.Normalizers import GlobalNormWithMask, get_layer_normalization
from aife_py.Optimizer import get_lr_scheduler, get_optimizer


def _make_masked_input(batch=4, times=6, features=16, pad_value=-100.0):
    """Create a synthetic (B, T, F) embedding batch with trailing padded timesteps."""
    x = torch.randn(batch, times, features)
    x[0, -2:, :] = pad_value
    x[1, -1:, :] = pad_value
    return x


@pytest.mark.parametrize("fe_type", ["Dense", "Conv"])
@pytest.mark.parametrize("vae", [False, True])
@pytest.mark.parametrize("attn", ["None", "MultiHead", "Fourier"])
def test_autoencoder_forward_and_encoder_mode(fe_type, vae, attn):
    """Verify Dense/Conv, VAE/AE, and attention modes preserve shapes and masking."""
    x = _make_masked_input(batch=4, times=6, features=16, pad_value=-100.0)
    model = DenseAutoencoder_with_Mask_PT(
        features_in=16,
        features_out=8,
        times=6,
        te_n_layers=2,
        vae=vae,
        fe_type=fe_type,
        encoder_attention=attn,
        encoder_attention_heads=2,
        pad_value=-100.0,
    )
    out, latent, mu, log_var, mask_in, mask_lat = model(x, encoder_mode=False)
    assert out.shape == x.shape
    assert latent.shape == (4, model.times_out(), 8)
    assert mu.shape == latent.shape and log_var.shape == latent.shape
    assert mask_in.shape == (4, 6) and mask_lat.shape == (4, model.times_out())

    enc = model(x, encoder_mode=True)
    assert enc.shape == (4, model.times_out(), 8)
    assert "fe_type" in model.save_config()


@pytest.mark.parametrize("loss_type", ["InfoVAELoss", "MagnitudeDegreeLoss", "NMAELoss", "NMAEDeCorLoss"])
def test_feature_extractor_losses_and_diagnostics(loss_type):
    """All four 1.1.7 FE loss variants return finite scalar loss and 7 diagnostic keys."""
    x = _make_masked_input(batch=4, times=4, features=12, pad_value=0.0)
    model = DenseAutoencoder_with_Mask_PT(
        features_in=12,
        features_out=6,
        times=4,
        te_n_layers=2,
        vae=(loss_type == "InfoVAELoss"),
        fe_type="Dense",
        encoder_attention="None",
        pad_value=0.0,
    )
    loss_fn = feature_extractor_loss(pad_value=0.0, loss_type=loss_type, alpha=0.5, p_lambda=2.0, features_in=12)
    wrapped = TEFEModelWithLoss(model, loss_fn)
    wrapped.set_total_epochs(5)
    wrapped.set_epoch(2)
    loss, recon, diag = wrapped(x, x)
    assert torch.isfinite(loss)
    assert recon.shape == x.shape
    assert set(diag.keys()) == {
        "recon",
        "kld",
        "mmd",
        "magnitude",
        "pairwise_cosine",
        "mean_euc_distance",
        "decor",
    }


def test_global_norm_isoscore_and_cosine_scheduler():
    """Verify GlobalNormWithMask, 2D calc_IsoScore, and CosineAnnealing scheduler."""
    norm = get_layer_normalization(name="GlobalNorm", times=4, features=8, pad_value=-100.0)
    assert isinstance(norm, GlobalNormWithMask)
    x = _make_masked_input(batch=3, times=4, features=8, pad_value=-100.0)
    mask = (x.sum(dim=-1) == -100.0 * 8)
    y = norm(x, mask)
    assert y.shape == x.shape and torch.isfinite(y).all()

    iso = calc_IsoScore()(torch.randn(16, 8))
    assert torch.isfinite(iso)

    p = torch.nn.Linear(4, 2)
    opt = get_optimizer("Adam", p, lr_rate=1e-3)
    sched = get_lr_scheduler(
        opt,
        scheduler_type="CosineAnnealing",
        lr_warm_up_ratio=0.1,
        total_epochs=10,
        batches_per_epoch=4,
        max_lr=1e-3,
        min_lr=1e-5,
    )
    assert sched is not None
    opt.step()
    sched.step()


def test_fe_trainer_patience_and_final_epoch():
    """Verify TEFeatureExtractorTrainConfig supports patience + drop_last and early stopping."""
    model = DenseAutoencoder_with_Mask_PT(
        features_in=8, features_out=4, times=3, te_n_layers=1, encoder_attention="None", pad_value=0.0
    )
    cfg = TEFeatureExtractorTrainConfig(
        model=model,
        features=8,
        times=3,
        epochs=5,
        patience=2,
        drop_last=True,
        pad_value=0.0,
        fe_loss_type="NMAELoss",
    )
    trainer = TEFeatureExtractorTrainer(cfg)
    storage = trainer.create_metric_storage()
    assert "final_epoch" in storage
    assert trainer.check_convergence(
        metric_val={"loss": 1.0}, best_metric={"loss": 0.5}, epoch=2, last_checkpoint_epoch=0
    )
    assert not trainer.check_convergence(
        metric_val={"loss": 1.0}, best_metric={"loss": 0.5}, epoch=1, last_checkpoint_epoch=0
    )
