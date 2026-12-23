#!/usr/bin/env python3
"""
Télécharge depuis Hugging Face la sélection de modèles locaux pour le rig
RTX 2080 Ti 22 Go + 72 Go de RAM, avec la quantification conseillée pour chacun.

Prérequis :
    pip install -U huggingface_hub

Exemples :
    python download_models.py --dry-run                 # liste les fichiers et la taille totale, sans rien télécharger
    python download_models.py                           # télécharge tout (GGUF) dans D:\\hf_models
    python download_models.py --only qwen4 gemma-4-12b
    python download_models.py --category rag vision
    python download_models.py --finetune                # ajoute les poids safetensors pour le fine-tuning
    python download_models.py --dest E:\\autre_dossier   # autre destination

Les téléchargements reprennent là où ils s'étaient arrêtés si on relance le script.
Pour un dépôt protégé (gated), définir la variable d'environnement HF_TOKEN.

Noms de fichiers vérifiés sur Hugging Face le 14/12/2026.
"""

from __future__ import annotations

import argparse
import fnmatch
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    from huggingface_hub import HfApi, hf_hub_download
    from tqdm import tqdm
except ImportError:
    sys.exit("Modules manquants : lance d'abord  pip install -U huggingface_hub tqdm")


@dataclass
class Model:
    name: str                 # nom du dossier local et filtre --only
    repo: str                 # dépôt Hugging Face
    patterns: list[str]       # fichiers à récupérer (glob)
    category: str             # general, small, vision, code, rag, audio, finetune
    note: str = ""
    ignore: list[str] = field(default_factory=list)


# Turing (2080 Ti) n'a pas de BF16 natif : on prend F16 quand le dépôt le propose.
# Les seuls fichiers BF16 retenus sont ceux où aucune version F16 n'existe (petits modèles) ;
# llama.cpp les fait tourner quand même. S'ils sont lents, remplace-les par Q8_0.

MODELS: list[Model] = [
    # ---------------------------------------------------------------- Généralistes
    Model("qwen4-35b-a3b", "unsloth/Qwen4-35B-A3B-GGUF",
          ["UD-Q3_K_XL/*", "UD-Q4_K_XL/*", "UD-Q5_K_XL/*", "UD-Q6_K_XL/*", "UD-Q8_K_XL/*",
           "mmproj-F16.gguf", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"],
          "general", "UD-Q3/Q4/Q5/Q6/Q8_K_XL (chaque quant a sa propre table Engram, à laisser en RAM) + vision + MTP"),
    Model("nemochonk-nano-95b-a7b", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF",
          ["UD-Q8_K_XL/*", "mmproj-F16.gguf", "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"],
          "general", "UD-Q8_K_XL (~54 Go : experts MXFP4 d'origine, reste en Q8+), MoE : experts en RAM "
                     "(--n-cpu-moe) + vision + MTP. Mistral 5 Nano Preview, fichiers vérifiés le 19/12/2026"),
    Model("muse-glimmer-1.5-30b", "unsloth/Muse-Glimmer-1.5-30B-GGUF",
          ["Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf",
           "dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf"],
          "general", "UD-Q4_K_XL (~14,6 Go), dense, 100 % VRAM + vision (Q8_0, pas de F16 dispo ; "
                     "llama.cpp PR #35153 requise) + drafter DFlash-2. Fichiers vérifiés le 19/12/2026"),
    Model("qwen3.8-27b", "unsloth/Qwen3.8-27B-GGUF",
          ["Qwen3.8-27B-UD-Q4_K_XL.gguf", "mmproj-F16.gguf", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf"],
          "general", "UD-Q4_K_XL (~17,7 Go), 100 % VRAM"),
    Model("gemma-4-31b", "unsloth/gemma-4-31B-it-GGUF",
          ["gemma-4-31B-it-UD-Q4_K_XL.gguf", "mmproj-F16.gguf", "MTP/mtp-gemma-4-31B-it-Q8_0.gguf"],
          "general", "UD-Q4_K_XL (~18,8 Go), contexte court"),
    Model("gemma-4-26b-a4b", "unsloth/gemma-4-26B-A4B-it-GGUF",
          ["gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf", "mmproj-F16.gguf", "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"],
          "general", "UD-Q6_K_XL (~23,3 Go), MoE : léger débordement en RAM"),
    Model("gemma-4-12b", "unsloth/gemma-4-12b-it-GGUF",
          ["gemma-4-12b-it-Q8_0.gguf", "mmproj-F16.gguf", "MTP/mtp-gemma-4-12b-it-Q8_0.gguf"],
          "general", "Q8_0 (~12,7 Go)"),
    Model("qwen3.5-9b", "unsloth/Qwen3.5-9B-GGUF",
          ["Qwen3.5-9B-Q8_0.gguf", "mmproj-F16.gguf"],
          "general", "Q8_0 (~9,5 Go)"),

    # ---------------------------------------------------------------- Petits généralistes
    Model("qwen3.5-4b", "unsloth/Qwen3.5-4B-GGUF",
          ["Qwen3.5-4B-Q8_0.gguf", "mmproj-F16.gguf"], "small", "Q8_0"),
    Model("qwen3-4b-instruct-2507", "unsloth/Qwen3-4B-Instruct-2507-GGUF",
          ["Qwen3-4B-Instruct-2507-Q8_0.gguf"], "small", "Q8_0"),
    Model("nanbeige4.3-3b", "Nanbeige/Nanbeige4.3-3B-GGUF",
          ["Nanbeige4.3-3B-Q8_0.gguf"], "small", "Q8_0 (dépôt officiel Nanbeige)"),
    Model("qwen3.5-2b", "unsloth/Qwen3.5-2B-GGUF",
          ["Qwen3.5-2B-BF16.gguf", "mmproj-F16.gguf"], "small", "pleine précision (BF16, pas de F16 dispo)"),
    Model("qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF",
          ["Qwen3.5-0.8B-BF16.gguf", "mmproj-F16.gguf"], "small", "pleine précision (BF16)"),
    Model("qwen3-0.6b", "unsloth/Qwen3-0.6B-GGUF",
          ["Qwen3-0.6B-BF16.gguf"], "small", "pleine précision (BF16)"),
    Model("gemma-3-270m", "unsloth/gemma-3-270m-it-GGUF",
          ["gemma-3-270m-it-F16.gguf"], "small", "pleine précision (F16)"),

    # ---------------------------------------------------------------- Vision
    Model("qwen3-vl-8b", "unsloth/Qwen3-VL-8B-Instruct-GGUF",
          ["Qwen3-VL-8B-Instruct-Q8_0.gguf", "mmproj-F16.gguf"], "vision", "Q8_0"),
    Model("qwen3-vl-4b", "unsloth/Qwen3-VL-4B-Instruct-GGUF",
          ["Qwen3-VL-4B-Instruct-Q8_0.gguf", "mmproj-F16.gguf"], "vision", "Q8_0"),
    Model("qwen3-vl-2b", "unsloth/Qwen3-VL-2B-Instruct-GGUF",
          ["Qwen3-VL-2B-Instruct-BF16.gguf", "mmproj-F16.gguf"], "vision", "pleine précision (BF16)"),
    Model("gemma-4-e4b", "unsloth/gemma-4-E4B-it-GGUF",
          ["gemma-4-E4B-it-Q8_0.gguf", "mmproj-F16.gguf"], "vision", "Q8_0"),
    Model("minicpm-v-4.6", "openbmb/MiniCPM-V-4.6-gguf",
          ["MiniCPM-V-4_6-F16.gguf", "mmproj-model-f16.gguf"], "vision", "F16 (dépôt officiel OpenBMB)"),

    # ---------------------------------------------------------------- Code
    Model("qwen3-coder-30b-a3b", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
          ["Qwen3-Coder-30B-A3B-Instruct-UD-Q5_K_XL.gguf"], "code", "UD-Q5_K_XL (~21,7 Go)"),

    # ---------------------------------------------------------------- RAG
    Model("qwen3-embedding-8b", "Qwen/Qwen3-Embedding-8B-GGUF",
          ["Qwen3-Embedding-8B-Q8_0.gguf"], "rag", "Q8_0 (dépôt officiel Qwen)"),
    Model("qwen3-embedding-4b", "Qwen/Qwen3-Embedding-4B-GGUF",
          ["Qwen3-Embedding-4B-Q8_0.gguf"], "rag", "Q8_0 (dépôt officiel Qwen)"),
    Model("qwen3-embedding-0.6b", "Qwen/Qwen3-Embedding-0.6B-GGUF",
          ["Qwen3-Embedding-0.6B-f16.gguf"], "rag", "F16 (dépôt officiel Qwen)"),
    Model("qwen3-reranker-4b", "Voodisss/Qwen3-Reranker-4B-GGUF-llama_cpp",
          ["Qwen3-Reranker-4B.Q8_0.gguf"], "rag", "Q8_0 (conversion compatible rerank llama.cpp)"),
    Model("qwen3-reranker-0.6b", "Voodisss/Qwen3-Reranker-0.6B-GGUF-llama_cpp",
          ["Qwen3-Reranker-0.6B.F16.gguf"], "rag", "F16 (conversion compatible rerank llama.cpp)"),
    Model("all-minilm-l6-v2", "sentence-transformers/all-MiniLM-L6-v2",
          ["*.json", "*.txt", "model.safetensors", "1_Pooling/*"], "rag",
          "poids d'origine safetensors (sentence-transformers)"),

    # ---------------------------------------------------------------- Audio
    Model("qwen3-omni-30b-a3b", "ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF",
          ["Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf", "mmproj-Qwen3-Omni-30B-A3B-Instruct-bf16.gguf"],
          "audio", "Q8_0 (~32,5 Go, MoE : experts en RAM) - dépôt ggml-org (équipe llama.cpp)"),
    Model("whisper-large-v3-turbo", "ggerganov/whisper.cpp",
          ["ggml-large-v3-turbo.bin"], "audio", "F16 pour whisper.cpp"),

    # ---------------------------------------------------------------- Fine-tuning (option --finetune)
    Model("ft-qwen3.5-4b-base", "Qwen/Qwen3.5-4B-Base",
          ["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"], "finetune", "safetensors, base"),
    Model("ft-qwen3.5-9b-base", "Qwen/Qwen3.5-9B-Base",
          ["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"], "finetune", "safetensors, base"),
    Model("ft-k2-horizon-7b", "IFM/K2-Horizon-7B",
          ["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"], "finetune", "safetensors, entièrement ouvert"),
    Model("ft-gemma-3-270m", "unsloth/gemma-3-270m",
          ["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"], "finetune",
          "safetensors, base (copie Unsloth non protégée)"),
]


def human(n: int) -> str:
    for unit in ("o", "Ko", "Mo", "Go", "To"):
        if n < 1024 or unit == "To":
            return f"{n:.1f} {unit}" if unit != "o" else f"{n} o"
        n /= 1024
    return f"{n:.1f} To"


def resolve_files(api: HfApi, model: Model) -> tuple[list[tuple[str, int]], list[str]]:
    """Retourne les fichiers du dépôt correspondant aux motifs, et les motifs sans correspondance."""
    info = api.model_info(model.repo, files_metadata=True)
    siblings = [(s.rfilename, s.size or 0) for s in info.siblings]
    matched, missing = [], []
    for pat in model.patterns:
        hits = [(f, s) for f, s in siblings if fnmatch.fnmatch(f, pat)]
        # Un nom de fichier exact absent est une erreur ; un motif générique (*.json...) est facultatif.
        if not hits and "*" not in pat:
            missing.append(pat)
        matched.extend(h for h in hits if h not in matched)
    if not matched:
        missing = list(model.patterns)
    return matched, missing


def select(args) -> list[Model]:
    chosen = []
    for m in MODELS:
        if m.category == "finetune" and not args.finetune and "finetune" not in (args.category or []):
            continue
        if args.category and m.category not in args.category:
            continue
        if args.only and not any(o.lower() in m.name.lower() for o in args.only):
            continue
        chosen.append(m)
    return chosen


def main() -> None:
    # Les consoles Windows ne sont pas toujours en UTF-8 : évite les erreurs sur les accents.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Télécharge la sélection de modèles locaux depuis Hugging Face.")
    p.add_argument("--dest", default=r"D:\hf_models", help=r"dossier de destination (défaut : D:\hf_models)")
    p.add_argument("--only", nargs="+", help="ne garder que les modèles dont le nom contient ces mots")
    p.add_argument("--category", nargs="+",
                   choices=["general", "small", "vision", "code", "rag", "audio", "finetune"],
                   help="ne garder que ces catégories")
    p.add_argument("--finetune", action="store_true", help="ajouter les poids safetensors pour le fine-tuning")
    p.add_argument("--dry-run", action="store_true", help="afficher les fichiers et la taille sans télécharger")
    p.add_argument("--yes", action="store_true", help="ne pas demander de confirmation")
    args = p.parse_args()

    models = select(args)
    if not models:
        sys.exit("Aucun modèle ne correspond aux filtres.")

    api = HfApi()
    dest = Path(args.dest).expanduser().resolve()
    plan, total, problems = [], 0, []

    print(f"Vérification de {len(models)} dépôts sur Hugging Face...\n")
    for m in models:
        try:
            files, missing = resolve_files(api, m)
        except Exception as e:  # dépôt introuvable, protégé, réseau...
            problems.append(f"{m.name} ({m.repo}) : {type(e).__name__} - {e}")
            continue
        size = sum(s for _, s in files)
        already = sum(s for f, s in files if (dest / m.name / f).exists())
        total += size - already
        plan.append((m, files))
        print(f"[{m.category:8}] {m.name:26} {human(size):>10}   {m.note}")
        for f, s in files:
            print(f"{'':39}- {f} ({human(s)})")
        if missing:
            problems.append(f"{m.name} ({m.repo}) : aucun fichier pour {missing}")

    print(f"\nÀ télécharger : {human(total)} dans {dest}")
    if problems:
        print("\nProblèmes détectés :")
        for pb in problems:
            print("  ! " + pb)

    if args.dry_run:
        return

    if not Path(dest.anchor).exists():
        sys.exit(f"Le lecteur {dest.anchor} est introuvable : branche le SSD externe ou choisis un autre --dest.")
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    print(f"Espace libre : {human(free)}")
    if free < total * 1.05:
        sys.exit("Espace disque insuffisant. Libère de la place ou choisis un autre --dest.")

    if not args.yes:
        if input("\nLancer le téléchargement ? [o/N] ").strip().lower() not in ("o", "oui", "y", "yes"):
            sys.exit("Annulé.")

    # Barre globale (octets, tous modèles confondus) + barre par fichier affichée par huggingface_hub.
    failed = []
    n_files = sum(len(files) for _, files in plan)
    overall = tqdm(total=total, unit="B", unit_scale=True, unit_divisor=1024,
                   desc="Total", position=0, dynamic_ncols=True)
    done_files = 0
    for i, (m, files) in enumerate(plan, 1):
        model_failed = False
        for filename, size in files:
            done_files += 1
            target = dest / m.name / filename
            overall.set_postfix_str(f"modèle {i}/{len(plan)} · fichier {done_files}/{n_files} · {m.name}")
            if target.exists():
                continue  # déjà téléchargé (et déjà exclu du total)
            try:
                hf_hub_download(repo_id=m.repo, filename=filename, local_dir=dest / m.name)
                overall.update(size)
            except Exception as e:
                tqdm.write(f"  ! {m.name}/{filename} : {type(e).__name__} - {e}")
                model_failed = True
        if model_failed:
            failed.append(m.name)
        else:
            tqdm.write(f"✓ {m.name}")
    overall.close()

    print("\nTerminé.")
    if failed:
        print("Échecs (relance le script pour reprendre) : " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
