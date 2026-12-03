"""Strict Metal backend and streamed ridge solver, shared by word decoding and mTRF fitting."""

import os

import torch


def requested_device(name):
    if name == 'mps':
        name = os.environ.get('MEG_STUDY_DEVICE', name)
    if name == 'mps':
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0') != '0':
            raise SystemExit('Unset PYTORCH_ENABLE_MPS_FALLBACK; MPS runs must not fall back to CPU.')
        if not torch.backends.mps.is_available():
            raise SystemExit('GPU not visible to PyTorch in this session (MPS unavailable); no CPU fallback.')
        # Test a real GPU operation, not merely the compile-time availability flag.
        x = torch.ones((2, 2), device='mps', dtype=torch.float32)
        if (x @ x).sum().item() != 8.0:
            raise RuntimeError('Metal smoke check on device did not produce the expected result')
    return torch.device(name)


class RidgeAccumulator:
    """Batch sufficient statistics on device, with an optional unpenalized final column.

    MPS arithmetic is FP32. Diagonal equilibration precedes Cholesky. Fail on
    nonpositive systems or large residuals; do not silently change alpha or device.
    """

    def __init__(self, features, targets, device, batch_shape=(), dtype=torch.float32):
        self.xx = torch.zeros((*batch_shape, features, features), device=device, dtype=dtype)
        self.xy = torch.zeros((*batch_shape, features, targets), device=device, dtype=dtype)

    def add(self, x, y):
        x = torch.as_tensor(x, device=self.xx.device, dtype=self.xx.dtype)
        y = torch.as_tensor(y, device=self.xy.device, dtype=self.xy.dtype)
        xt = x.transpose(-1, -2)
        self.xx.add_(xt @ x)
        self.xy.add_(xt @ y)


def solve_ridge(xx, xy, alpha, unpenalized_last=True):
    """Solve (X'X + alpha * I)w = X'Y without moving the fit off-device."""
    a = (xx + xx.mT) * .5
    diagonal = a.diagonal(dim1=-2, dim2=-1)
    diagonal[..., : -1 if unpenalized_last else None].add_(alpha)
    scale = diagonal.clamp_min(torch.finfo(a.dtype).tiny).rsqrt()
    balanced = a * scale[..., None, :] * scale[..., :, None]
    rhs = xy * scale[..., :, None]
    chol, info = torch.linalg.cholesky_ex(balanced)
    if torch.any(info != 0).item():
        raise FloatingPointError('Ridge FP32 system is not positive definite; no fallback or alpha change.')
    inter = torch.linalg.solve_triangular(chol, rhs, upper=False)
    z = torch.linalg.solve_triangular(chol.mT, inter, upper=True)
    resid = (balanced @ z - rhs).abs().amax() / rhs.abs().amax().clamp_min(1e-20)
    if not torch.isfinite(z).all().item() or not torch.isfinite(resid).item() or resid.item() > 2e-4:
        raise FloatingPointError(f'Ridge FP32 solve failed residual check ({resid.item():.3g}).')
    return z * scale[..., :, None]
