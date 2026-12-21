"""Convert Neuronpedia's pre-fitted Jacobian lens (torch file; huggingface.co/neuronpedia/jacobian-lens, Apache-2.0) to
an npz of per-layer (d, d) float32 matrices L<l>, once, keyed by the file's sha256. No model is loaded.

    python scripts/think_edit/jlens_convert.py --pt <file.pt> --sha256 <expected> --n-layers 28 --d 2048 --out <npz>

torch.load(weights_only=True): tensors / dicts / lists only, no pickled code. The file's structure is not documented
here; te_core.parse_jlens accepts one (L, d, d) stack or per-layer (d, d) entries and fails loudly with the observed
structure otherwise (JLENS_CONVERT_FAIL). The orientation (J h vs h J) is decided at run time by e2's check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import te_core as K   # noqa: E402


def flatten(obj, prefix: str = "") -> dict:
    import torch
    out = {}
    if isinstance(obj, torch.Tensor):
        out[prefix or "tensor"] = obj.detach().to(torch.float32).cpu().numpy()
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}.{i}" if prefix else str(i)))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--n-layers", type=int, required=True)
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    got = K.file_sha256(a.pt)
    if got != a.sha256:
        print(f"JLENS_CONVERT_FAIL sha256 {got} != pinned {a.sha256}", flush=True)
        return 1
    import torch
    obj = torch.load(a.pt, map_location="cpu", weights_only=True)
    flat = flatten(obj)
    try:
        J, info = K.parse_jlens(flat, a.n_layers, a.d)
    except ValueError as e:
        print(f"JLENS_CONVERT_FAIL {e}", flush=True)
        return 1
    bias = [k for k, v in flat.items() if v.shape and v.shape[-1] == a.d and v.shape[-2:] != (a.d, a.d)]
    if bias:
        print(f"JLENS_CONVERT_FAIL extra (.., d) tensors {bias[:8]}: an affine lens (bias) is not supported by "
              "think_edit's linear readout; inspect the file before running e2/e3", flush=True)
        return 1
    meta = dict(source_sha256=got, parse=info, layers=sorted(J), other_tensors=[k for k in flat if
                                                                                 flat[k].shape[-2:] != (a.d, a.d)])
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta)), **{f"L{l}": v for l, v in J.items()})
    os.replace(tmp, a.out)
    print(f"JLENS_CONVERT_OK layers={sorted(J)} kind={info.get('kind')} other={meta['other_tensors'][:8]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
