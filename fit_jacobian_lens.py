"""Ajuste le Jacobian lens (Gurnee et al., 2026) d'un modèle, avec l'implémentation de
référence de lexframe (lexframe.baselines.JacobianLens).

Pas d'entraînement par gradient : pour chaque couche l, J_l = moyenne, sur les tokens
de --size séquences de 128 tokens, de la jacobienne de la sortie de la dernière couche
par rapport à l'entrée du bloc l. Coût : une rétropropagation dans tout le modèle par
groupe de 8 dimensions cachées et par séquence (hidden / 8 par séquence).

Textes : les mêmes documents FineWeb que la calibration de LexFrame dans
compare_readings.py (--calib-skip-docs, après la validation du tuned lens), pour que
les méthodes ajustées le soient sur le même domaine.

Sortie : lenses/<modèle>-jacobian.pt = {"jacobian": [n_layers, H, H] float16, métadonnées}
(J[l] s'applique à l'entrée du bloc l, convention lexframe ; cf. compare_readings.py).

Usage :
    python fit_jacobian_lens.py --model qwen3.5-2b
    python fit_jacobian_lens.py --model qwen3.5-2b --size 3 --out lenses/qwen3.5-2b-pilot-jacobian.pt  # essai
"""
import os
# GPU Intel (XPU) : allocations > 4 Go (cf. train_lens.py). Avant l'import de torch.
os.environ["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] = "1"
os.environ["SYCL_PI_LEVEL_ZERO_USE_RELAXED_ALLOCATION_LIMITS"] = "1"

import argparse
import sys
import time
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):   # accents dans une console non UTF-8
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import torch
from tqdm import tqdm

import lexframe as lf
from lexframe.baselines import JacobianLens, _sequences
from compare_readings import fineweb_texts
from early_exit.models.factory import ModelFactory
from train_lens import stage


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=None, help="défaut : lenses/<modèle>-jacobian.pt")
    ap.add_argument("--size", type=int, default=100, help="séquences de 128 tokens (référence : 100)")
    ap.add_argument("--calib-skip-docs", type=int, default=1000, help="comme compare_readings.py")
    ap.add_argument("--docs", type=int, default=400, help="documents FineWeb lus (assez pour --size séquences)")
    ap.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    ap.add_argument("--subset", default="sample-10BT")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out or f"lenses/{args.model}-jacobian.pt")
    if out.exists() and not args.overwrite:   # avant tout chargement
        sys.exit(f"{out} existe déjà (--overwrite pour le refaire)")
    t_start = time.perf_counter()
    tqdm.write(f"\n######## Jacobian lens {args.model} -> {out} ########")

    stage(1, 3, f"Jacobian lens {args.model} : chargement du modèle")
    adapter = ModelFactory.load_class(name=args.model, quant=None)
    jl = JacobianLens(adapter.model, adapter.tokenizer)
    hidden = adapter.model.get_input_embeddings().weight.shape[1]

    stage(2, 3, f"Jacobian lens {args.model} : textes FineWeb (documents "
                f"{args.calib_skip_docs}..{args.calib_skip_docs + args.docs})")
    texts = fineweb_texts(args.dataset, args.subset, args.calib_skip_docs, args.docs)
    seqs = _sequences(jl._m, texts, limit=args.size)   # découpage de la référence (128 tokens, BOS)
    if len(seqs) < args.size:
        sys.exit(f"seulement {len(seqs)} séquences sur {args.size} : augmenter --docs")

    stage(3, 3, f"Jacobian lens {args.model} : ajustement sur {len(seqs)} séquences de {seqs[0].shape[1]} tokens "
                f"({hidden // 8} rétropropagations par séquence ; barre « Jacobian lens » de lexframe)")
    t0 = time.perf_counter()
    jl.fit(seqs, size=args.size)
    J = jl.jacobian.cpu()

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": args.model,
        "jacobian": J,
        "n_layers": int(J.shape[0]),
        "hidden": int(J.shape[1]),
        "size": len(seqs),
        "seq_len": int(seqs[0].shape[1]),
        "texts": f"{args.dataset}/{args.subset} docs {args.calib_skip_docs}..{args.calib_skip_docs + args.docs}",
        "lexframe": getattr(lf, "__version__", "?"),
        "fit_s": time.perf_counter() - t0,
    }, out)
    tqdm.write(f"Jacobian lens : {out} {tuple(J.shape)} ({(time.perf_counter() - t_start) / 60:.0f} min au total)")


if __name__ == "__main__":
    main()
