"""Pure array-level C8 adapter helpers. No paths, split selection, authorization,
model loading, or Test file access. Caller must authorize, verify and supply assets.
C1 encoder policy: batch 512, per-spectrum max-abs, FP32.
C5 condition policy: CPU head batch 4096; float64 train moments, float64
projection then float32 raw projection, float32 output. Never fit on evaluation rows.
"""
import hashlib
from pathlib import Path
import numpy as np
import torch

PROTOCOL_SHA = '120a27cc5943216535a20a9300236b5fdbf4cb64904e9b4383900fe62c08b9d8'
MATRIX_SHA = '84a4e1a768a7fa39d2e44d72b05b4555f59871867a75b2ba97dd1f7f1e30f831'
RNG = 20261207

def require(ok, why):
    if not ok:
        raise ValueError(why)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def check_protocol(freeze, matrix):
    require(sha(freeze) == PROTOCOL_SHA, 'protocol SHA mismatch')
    require(sha(matrix) == MATRIX_SHA, 'matrix SHA mismatch')

def extract_encoder(model, spectra, rows, device):
    """Only touches supplied row indices. No implicit fallback. Model already strict-loaded."""
    require(isinstance(rows, np.ndarray) and rows.dtype == np.int64 and rows.ndim == 1
            and len(rows) > 0 and len(np.unique(rows)) == len(rows)
            and rows.min() >= 0 and rows.max() < spectra.shape[0], 'invalid rows')
    require(spectra.ndim == 2 and spectra.dtype == np.float32, 'invalid spectra')
    require(device == 'cpu' or (device == 'cuda' and torch.cuda.is_available()), 'device unavailable')
    model = model.to(device).eval()
    raw, prob = [], []
    with torch.inference_mode(), torch.autocast(device_type=device, enabled=False):
        for start in range(0, len(rows), 512):
            x = np.stack([np.asarray(spectra[int(i)], dtype=np.float32).copy()
                          for i in rows[start:start+512]])
            require(np.isfinite(x).all(), 'nonfinite spectrum')
            # Exact same per-spectrum operation as QM9SSpectrumDataset._normalize.
            for v in x:
                vmax = np.max(np.abs(v))
                if vmax > 0:
                    v[:] = v / vmax
            z = model.encoder(torch.from_numpy(x[:, None, :]).to(device))
            p = torch.sigmoid(model.feature_head(z))
            raw.append(z.cpu().numpy()); prob.append(p.cpu().numpy())
    z, p = np.concatenate(raw), np.concatenate(prob)
    require(z.shape == (len(rows), 256) and z.dtype == np.float32 and np.isfinite(z).all(), 'bad raw embedding')
    require(p.ndim == 2 and p.shape[0] == len(rows) and p.dtype == np.float32 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), 'bad head probabilities')
    return z, p

def standardized(raw, mean, std):
    require(raw.dtype == mean.dtype == std.dtype == np.float32 and raw.ndim == 2
            and raw.shape[1] == 256 and mean.shape == std.shape == (256,)
            and np.isfinite(raw).all() and np.isfinite(mean).all() and np.isfinite(std).all()
            and (std > 0).all(), 'invalid C1 standardization')
    return ((raw - mean) / std).astype(np.float32)

def semantic_raw(raw, head_weight, head_bias):
    require(raw.dtype == np.float32 and raw.ndim == 2 and raw.shape[1] == 256
            and np.isfinite(raw).all(), 'invalid UV embedding')
    w, b = head_weight.detach().cpu().float(), head_bias.detach().cpu().float()
    require(tuple(w.shape)==(15,256) and tuple(b.shape)==(15,), 'invalid UVSPEC15 head')
    with torch.inference_mode(), torch.autocast(device_type='cpu', enabled=False):
        return np.concatenate([torch.sigmoid(torch.nn.functional.linear(torch.from_numpy(raw[i:i+4096].copy()),w,b)).numpy() for i in range(0,len(raw),4096)]).astype(np.float32)

def matched_raw(raw, R_fixed):
    require(raw.dtype == np.float32 and raw.ndim == 2 and raw.shape[1] == 256 and np.isfinite(raw).all(), 'invalid UV embedding')
    require(R_fixed.dtype == np.float64 and R_fixed.shape == (15,256) and np.array_equal(R_fixed,np.random.default_rng(RNG).normal(size=(15,256))), 'wrong R_fixed')
    with torch.inference_mode(), torch.autocast(device_type='cpu', enabled=False):
        return (torch.from_numpy(raw.astype(np.float64)) @ torch.from_numpy(R_fixed).t()).numpy().astype(np.float32)

def train_moments(train_raw, saved_mean32, saved_std32):
    """Call only on verified TRAIN rows; recover original historical C5 FP64 moments.
    Verify stored FP32 moments; separately replay cached validation and train conditions
    before authorizing use of recovered moments. No evaluation data used for fitting.
    """
    require(train_raw.dtype == np.float32 and train_raw.ndim == 2 and train_raw.shape[1] == 15 and np.isfinite(train_raw).all(), 'bad train conditions')
    mu = train_raw.astype(np.float64).mean(0)
    sd = train_raw.astype(np.float64).std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    require(np.array_equal(mu.astype(np.float32), saved_mean32) and np.array_equal(sd.astype(np.float32), saved_std32), 'historical train statistics mismatch')
    return mu, sd

def apply_condition(raw, moments):
    mu, sd = moments
    require(raw.dtype == np.float32 and raw.ndim == 2 and raw.shape[1] == 15 and np.isfinite(raw).all() and mu.dtype == sd.dtype == np.float64 and mu.shape == sd.shape == (15,) and np.isfinite(mu).all() and np.isfinite(sd).all() and (sd > 0).all(), 'invalid condition normalization')
    return ((raw - mu) / sd).astype(np.float32)

def permutation(n):
    require(n > 0, 'empty split')
    return np.random.default_rng(RNG).permutation(n).astype(np.int64)
