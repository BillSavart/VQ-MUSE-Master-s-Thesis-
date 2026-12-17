"""An editor's checkpoint with another decoder: `ae30_train.py --decoder-of` trains a decoder again in the same latent space, so
that an editor trained in that space keeps its weights. Refuses an auto-encoder whose encoder or normalization differs.

    python cont_edit/r30_swap_ae.py --ckpt <editor last.tar> --ae <auto-encoder last.tar> --out <new editor last.tar>
"""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    for k in ("ckpt", "ae", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    ck, ae = (torch.load(p, map_location="cpu", weights_only=False) for p in (a.ckpt, a.ae))
    have = {k[3:]: v for k, v in ck["ema"].items() if k.startswith("ae.")}
    if ck["conf"].get("ae") != ae["conf"] or have.keys() != ae["ema"].keys():
        raise SystemExit("not the same auto-encoder settings")
    other = [k for k in have if not k.startswith("dec.") and not torch.equal(have[k], ae["ema"][k])]
    if other:
        raise SystemExit(f"the encoder or the normalization differs: {other[:3]}")
    ck["ema"].update({f"ae.{k}": v for k, v in ae["ema"].items()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({k: ck[k] for k in ("ema", "conf", "args", "step") if k in ck}, a.out)
    print(f"{a.out}: {sum(not torch.equal(have[k], ae['ema'][k]) for k in have)} decoder tensors replaced")


if __name__ == "__main__":
    main()
