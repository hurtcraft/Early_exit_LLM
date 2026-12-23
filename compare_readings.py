"""Logit lens vs tuned lens vs lexframe : lisent-ils la même chose ?

Pour des tokens tirés de textes jamais vus par aucun lens, à chaque couche de la
plage du tuned lens (n_layers // 2 .. dernière), chaque lens donne une distribution
sur le vocabulaire. On mesure :
  A. accord entre lens, deux à deux : divergence de Jensen-Shannon, accord top-1,
     recouvrement des top-10 (Jaccard) ;
  B. chaque lens vs la sortie finale du modèle : KL(finale || lens), accord top-1,
     log10 du rang du top-1 final dans le lens ;
  C. entropie croisée sur le vrai token suivant.
Moyennes par couche, IC 95 % par bootstrap sur les séquences (les positions d'une
même séquence ne sont pas indépendantes), différences appariées entre lens.

Jeux d'évaluation :
  wikitext : WikiText-103 test, séquences de --wikitext-len tokens (neutre).
  fineweb  : les séquences de validation FineWeb du tuned lens (même distribution
             que son entraînement, jamais vues).
Lexframe est calibré sur FineWeb (documents après la validation du tuned lens),
comme le tuned lens est entraîné sur FineWeb.

Numérotation : couche i = sortie du bloc i (convention de early_exit/layers.py).
Chez lexframe la couche 0 est l'embedding : couche i ici = trace[i + 1] lexframe.
Contrôles (le script s'arrête si l'un échoue) : états cachés identiques entre
lexframe et l'adapter, dernière couche identique pour les trois lens, reproduction
des évaluations enregistrées dans le fichier du tuned lens.

Usage :
  python compare_readings.py --pilot                  # 5 séquences / jeu, chronométrage
  python compare_readings.py                          # production
  python compare_readings.py --model qwen3.5-4b --datasets wikitext
"""
import os
# GPU Intel (XPU) : allocations > 4 Go (cf. train_lens.py). Avant l'import de torch.
os.environ["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] = "1"
os.environ["SYCL_PI_LEVEL_ZERO_USE_RELAXED_ALLOCATION_LIMITS"] = "1"

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

# Console Windows en GBK / cp1252 : les accents (« contrôle », « séq ») feraient planter
# print / tqdm (UnicodeEncodeError). On force l'UTF-8 sur la sortie.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

import lexframe as lf
from early_exit.layers import _forward_trace
from early_exit.lens import TunedLens, _device, _hidden_size
from early_exit.models.factory import ModelFactory
from early_exit.utils import timestamp
from train_lens import load_sequences

LENSES = ["logit", "tuned", "lexframe"]
PAIRS = [("logit", "tuned"), ("logit", "lexframe"), ("tuned", "lexframe")]
COLORS = {"logit": "#eb6834", "tuned": "#2a78d6", "lexframe": "#00b894",      # validés
          "logit-tuned": "#6a4ce2", "logit-lexframe": "#f2a600", "tuned-lexframe": "#008a17"}
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

PROMPTS = [
    "The Eiffel Tower is located in the city of",
    "The capital of Japan is",
    "The opposite of hot is",
    "def fibonacci(n):\n    if n < 2:\n        return",
]
TOPK = 10            # « top-k » : le top-1 du modèle complet est dans les k premiers du lens
MIN_POS = 16         # premières positions ignorées (activations énormes, position 0 à part chez lexframe)
TOL_COS = 0.999       # contrôle 1 : cosinus minimal entre états lexframe et adapter
TOL_FINAL_JS = 5e-3   # contrôle 2 : JS moyenne max à la dernière couche
TOL_TIE = 0.25        # contrôle 2 (pas de bf16 = 0,125 pour des logits entre 16 et 32) : écart top-1 / top-2 (nats) sous lequel un désaccord est une égalité
TOL_REPRO_TOP1 = 0.01  # contrôle 4 : écart absolu max d'accord top-1
TOL_REPRO_KL = 0.05    # contrôle 4 : écart relatif max de KL


class CheckFailed(RuntimeError):
    pass


# ---------- Données ----------

def wikitext_sequences(tokenizer, n: int, seq_len: int) -> list:
    """n séquences [1, seq_len] réparties uniformément sur WikiText-103 test."""
    from datasets import load_dataset
    text = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    n_chunks = len(ids) // seq_len
    if n_chunks < n:
        raise RuntimeError(f"WikiText test : {n_chunks} séquences < {n}")
    starts = np.linspace(0, n_chunks - 1, n).round().astype(int) * seq_len
    return [torch.tensor(ids[s:s + seq_len], dtype=torch.long)[None] for s in starts]


def fineweb_texts(dataset: str, subset: str | None, skip: int, n: int) -> list:
    """Documents FineWeb skip .. skip + n (texte brut), pour la calibration de lexframe."""
    from datasets import load_dataset
    ds = load_dataset(dataset, subset, split="train", streaming=True)
    texts = []
    bar = tqdm(total=skip + n, desc="documents FineWeb (calibration)", unit="doc")
    for k, doc in enumerate(ds):
        bar.update(1)
        if k >= skip:
            texts.append(doc["text"])
        if len(texts) >= n:
            break
    bar.close()
    return texts


def sample_positions(rng, seq_len: int, k: int) -> list:
    """k positions distinctes dans [MIN_POS, seq_len - 2] (le token suivant existe)."""
    return sorted(rng.choice(np.arange(MIN_POS, seq_len - 1), size=k, replace=False).tolist())


# ---------- Lectures ----------

def lex_trace(frame, ids: torch.Tensor):
    """Trace lexframe d'une séquence de token IDs."""
    try:
        return frame.trace(ids[0].cpu())
    except (TypeError, ValueError):
        return frame.trace(ids[0].tolist())


def as_2d(x) -> torch.Tensor:
    x = torch.as_tensor(x)
    return x.reshape(-1, x.shape[-1])


def readings(adapter, lens, trace, lex, pos: int, layers: list) -> dict:
    """Log-probabilités [n_layers, V] (float32) des trois lens à la position pos."""
    h = trace[layers, pos]                                           # [nL, H]
    out = {
        "logit": adapter.get_logits(h),
        "tuned": adapter.get_logits(torch.stack([lens(h[j], l) for j, l in enumerate(layers)])),
        "lexframe": as_2d(lex.at(pos)[[l + 1 for l in layers]].logits()),
    }
    dev = h.device
    return {k: F.log_softmax(v.to(dev).float(), dim=-1) for k, v in out.items()}


def js(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m = torch.logsumexp(torch.stack([a, b]), 0) - math.log(2)
    return 0.5 * (a.exp() * (a - m)).sum(-1) + 0.5 * (b.exp() * (b - m)).sum(-1)


def jaccard_top(a: torch.Tensor, b: torch.Tensor, k: int = 10) -> torch.Tensor:
    ta, tb = a.topk(k, -1).indices, b.topk(k, -1).indices
    inter = (ta[:, :, None] == tb[:, None, :]).any(-1).sum(-1).float()
    return inter / (2 * k - inter)


def token_metrics(lp: dict, target: int) -> dict:
    """Mesures d'un token, chacune [n_layers]. Référence = logit lens à la dernière
    couche = sortie du modèle."""
    final = lp["logit"][-1]
    p_final, top_final = final.exp(), final.argmax()
    top2 = final.topk(2).values
    m = {"margin_final": (top2[0] - top2[1]).repeat(len(lp["logit"]))}   # même forme [n_layers] que les autres
    for a, b in PAIRS:
        key = f"{a}-{b}"
        m[f"js/{key}"] = js(lp[a], lp[b])
        m[f"top1/{key}"] = (lp[a].argmax(-1) == lp[b].argmax(-1)).float()
        m[f"jaccard10/{key}"] = jaccard_top(lp[a], lp[b])
    for name in LENSES:
        x = lp[name]
        m[f"kl_final/{name}"] = (p_final * (final - x)).sum(-1)
        m[f"top1_final/{name}"] = (x.argmax(-1) == top_final).float()
        rank = (x > x[:, top_final, None]).sum(-1).float() + 1
        m[f"log10rank_final/{name}"] = torch.log10(rank)
        m[f"top{TOPK}_final/{name}"] = (rank <= TOPK).float()
        m[f"ce/{name}"] = -x[:, target]
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in m.items()}


# ---------- Contrôles ----------

def check_alignment(trace, lex, positions: list, layers: list) -> dict:
    """Contrôle 1 : trace[i] (adapter) == trace[i + 1] (lexframe)."""
    res = {"offset+1": [], "offset0": []}
    for pos in positions:
        mine = trace[layers, pos].float()
        for name, off in (("offset+1", 1), ("offset0", 0)):
            theirs = as_2d(lex.at(pos)[[l + off for l in layers]].vector).to(mine.device).float()
            res[name].append(F.cosine_similarity(mine, theirs, dim=-1).min().item())
    out = {k: min(v) for k, v in res.items()}
    out["ok"] = out["offset+1"] >= TOL_COS
    return out


def check_final(per_token: dict) -> dict:
    """Contrôle 2 : à la dernière couche, les trois lens donnent la sortie du modèle.
    Lexframe lit la dernière couche avec une norme finale en float32, l'adapter en
    bf16 : un top-1 peut basculer quand les deux premiers tokens sont quasi à égalité.
    Un désaccord top-1 n'est donc une erreur que si l'écart top-1 / top-2 de la sortie
    finale dépasse TOL_TIE nats ; la JS mesure l'égalité des distributions."""
    out = {}
    for a, b in PAIRS:
        key = f"{a}-{b}"
        out[f"js/{key}"] = float(np.mean([t[f"js/{key}"][-1] for t in per_token]))
        out[f"top1/{key}"] = float(np.mean([t[f"top1/{key}"][-1] for t in per_token]))
        out[f"top1_disagree_margins/{key}"] = [float(t["margin_final"][-1]) for t in per_token
                                               if t[f"top1/{key}"][-1] < 1]
    out["ok"] = all(v <= TOL_FINAL_JS for k, v in out.items() if k.startswith("js/")) and \
        all(m <= TOL_TIE for k, v in out.items() if k.startswith("top1_disagree") for m in v)
    return out


def check_reproduction(adapter, lens, val: list) -> dict:
    """Contrôle 4 : évaluations logit / tuned recalculées sur les séquences de
    validation FineWeb == celles enregistrées dans le fichier du lens."""
    saved = lens.meta.get("eval")
    if not saved:
        return {"ok": None, "note": "pas d'évaluation enregistrée dans le lens"}
    zero = TunedLens(_hidden_size(adapter), lens.layers).to(_device(adapter))  # = logit lens
    now = {"logit": zero.evaluate(adapter, val), "tuned": lens.evaluate(adapter, val)}
    out = {"ok": True}
    for name in ("logit", "tuned"):
        top1 = max(abs(a - b) for a, b in zip(now[name]["top1"], saved[name]["top1"]))
        kl = max(abs(a - b) / max(b, 1e-6) for a, b in zip(now[name]["kl"], saved[name]["kl"]))
        out[name] = {"max_abs_top1": top1, "max_rel_kl": kl}
        out["ok"] &= top1 <= TOL_REPRO_TOP1 and kl <= TOL_REPRO_KL
    return out


def require(name: str, result: dict, checks: dict, save):
    checks[name] = result
    if result.get("ok") is False:
        save()
        raise CheckFailed(f"contrôle « {name} » échoué : {result}")
    tqdm.write(f"contrôle {name} : {'OK' if result.get('ok') else 'non applicable'}")


# ---------- Statistiques ----------

def summarize(per_token: list, seq_of: list, n_boot: int, rng) -> dict:
    """Moyenne par couche + IC 95 % (bootstrap sur les séquences) de chaque mesure,
    et différences appariées entre lens pour les mesures vs finale / CE."""
    seqs = sorted(set(seq_of))
    idx = {s: [i for i, x in enumerate(seq_of) if x == s] for s in seqs}

    def seq_means(values):   # [n_seqs, n_layers]
        arr = np.stack(values)
        return np.stack([arr[idx[s]].mean(0) for s in seqs])

    boot = rng.integers(0, len(seqs), size=(n_boot, len(seqs)))

    def stats(sm):
        b = sm[boot].mean(1)
        return {"mean": sm.mean(0).tolist(),
                "lo": np.percentile(b, 2.5, axis=0).tolist(),
                "hi": np.percentile(b, 97.5, axis=0).tolist()}

    keys = per_token[0].keys()
    out = {k: stats(seq_means([t[k] for t in per_token])) for k in keys}
    for metric in ("kl_final", "top1_final", f"top{TOPK}_final", "log10rank_final", "ce"):
        if f"{metric}/logit" not in keys:
            continue
        for a, b in PAIRS:
            diff = seq_means([t[f"{metric}/{b}"] - t[f"{metric}/{a}"] for t in per_token])
            out[f"diff/{metric}/{b}-minus-{a}"] = stats(diff)
    return out


# ---------- Figures ----------

MAIN_PANELS = [   # tout par rapport à la baseline (modèle complet)
    ("kl_final", LENSES, "KL(full model ‖ lens) (nats)",
     "Distribution gap to the full model (lower = closer)"),
    ("top1_final", LENSES, "Fraction of tokens",
     "Top-1: same token as the full model (higher = better)"),
    (f"top{TOPK}_final", LENSES, "Fraction of tokens",
     f"Top-{TOPK}: full-model token in the lens top {TOPK} (higher = better)"),
    ("ce", LENSES, "Next-token perplexity (log scale)",
     "Predicting the actual text: perplexity (lower = better)"),
]
AGREEMENT_PANELS = [   # annexe : les lens entre eux
    ("js", PAIRS, "JS divergence (nats)", "Gap between two lenses (lower = closer)"),
    ("top1", PAIRS, "Fraction of tokens", "Both lenses pick the same token"),
    ("jaccard10", PAIRS, "Jaccard", "Overlap of their top-10 tokens"),
]


def plot(summary: dict, layers: list, title: str, path: Path):
    """Figure principale : chaque lens par rapport au modèle complet."""
    panels = [p for p in MAIN_PANELS if f"{p[0]}/logit" in summary]
    _plot_panels(summary, layers, panels, title, path, (2, 2), (13, 9))


def plot_agreement(summary: dict, layers: list, title: str, path: Path):
    """Annexe : accord des lens entre eux, deux à deux."""
    _plot_panels(summary, layers, AGREEMENT_PANELS, title, path, (1, 3), (16, 4.8))


def _plot_panels(summary, layers, panels, title, path, shape, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(*shape, figsize=size, constrained_layout=True)
    for ax, (metric, series, ylabel, group) in zip(np.ravel(axes), panels):
        for s in series:
            name = f"{s[0]}-{s[1]}" if isinstance(s, tuple) else s
            st = summary[f"{metric}/{name}"]
            if metric == "ce":   # affichée en perplexité = exp(CE moyenne) ; l'IC suit (exp croissante)
                st = {k: np.exp(st[k]) for k in ("mean", "lo", "hi")}
            c = COLORS[name]
            ax.fill_between(layers, st["lo"], st["hi"], color=c, alpha=0.15, linewidth=0)
            ax.plot(layers, st["mean"], color=c, linewidth=2, marker="o", markersize=4,
                    label=name.replace("-", " / "))
            # pas d'étiquette en bout de courbe : toutes les courbes convergent à la
            # dernière couche et les étiquettes s'y chevauchent ; la légende suffit
        # baseline = modèle complet (sortie de la dernière couche) : KL nulle, accord
        # top-1 parfait, perplexité du modèle
        baseline = {"kl_final": 0.0, "top1_final": 1.0, f"top{TOPK}_final": 1.0,
                    "ce": float(np.exp(summary["ce/logit"]["mean"][-1]))}.get(metric)
        if baseline is not None:
            ax.axhline(baseline, color=INK_2, linestyle="--", linewidth=1.2,
                       label=f"baseline (full model{f', {baseline:.1f}' if metric == 'ce' else ''})")
        if metric == "ce":
            ax.set_yscale("log")
        if metric in ("js", "kl_final"):
            ax.set_yscale("symlog", linthresh=1e-2)
            ax.set_ylim(bottom=0)          # divergences >= 0
        if metric.startswith(("top", "jaccard")):
            ax.set_ylim(-0.02, 1.02)
        ax.set_title(group, fontsize=10, color=INK, loc="left")
        ax.set_ylabel(ylabel, color=INK)
        ax.set_xlabel("layer (output of block i)", color=INK)
        ax.set_xticks(layers)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(x=0.12)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(title, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- Qualitatif ----------

def qualitative(adapter, lens, frame, layers: list, k: int = 5) -> list:
    tok = adapter.tokenizer
    dev = _device(adapter)
    rows = []
    for prompt in PROMPTS:
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        trace = _forward_trace(adapter, ids, keep=ids.shape[1])
        lp = readings(adapter, lens, trace, lex_trace(frame, ids), ids.shape[1] - 1, layers)
        table = {}
        for name in LENSES:
            top = lp[name].exp().topk(k, -1)
            table[name] = [[(tok.decode([int(i)]), round(float(p), 3)) for p, i in zip(pv, iv)]
                           for pv, iv in zip(top.values, top.indices)]
        rows.append({"prompt": prompt, "layers": layers, "top": table})
    return rows


def qualitative_md(rows: list) -> str:
    out = ["# Lectures par couche (dernier token, top-5)\n"]
    for r in rows:
        out.append(f"\n## `{r['prompt']!r}`\n")
        out.append("| couche | " + " | ".join(LENSES) + " |")
        out.append("|---|" + "---|" * len(LENSES))
        for j, l in enumerate(r["layers"]):
            cells = [", ".join(f"{t!r} {p:.2f}" for t, p in r["top"][n][j]).replace("|", "\\|")
                     for n in LENSES]
            out.append(f"| {l} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


# ---------- Principal ----------

def make_figures(summary, layers, model, name, n_tokens, n_seqs, out: Path):
    info = f"{name}, {n_tokens} tokens, {n_seqs} sequences, 95% CI"
    plot(summary, layers, f"{model}: each lens vs the full model ({info})",
         out / f"compare_{name}.png")
    plot_agreement(summary, layers, f"{model}: agreement between lenses ({info})",
                   out / f"agreement_{name}.png")
    tqdm.write(f"figures : {out / f'compare_{name}.png'}, {out / f'agreement_{name}.png'}")


def replot(d: Path, n_boot: int, seed: int):
    """Régénère les figures d'un dossier de résultats, sans modèle. Les mesures
    absentes d'anciens résultats (top-k) sont recalculées depuis per_token_*.npz."""
    report = json.loads((d / "results.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(seed)
    for name, ds in report["datasets"].items():
        s = ds["summary"]
        npz = d / f"per_token_{name}.npz"
        if f"top{TOPK}_final/logit" not in s and npz.exists():
            z = np.load(npz)
            # rang = 10 ** log10rank ; dans le top-k si rang <= k
            topk = {f"top{TOPK}_final/{lens}":
                    (np.round(10 ** z[f"log10rank_final__{lens}"]) <= TOPK).astype(np.float64)
                    for lens in LENSES}
            per_token = [{k: v[i] for k, v in topk.items()} for i in range(len(z["seq"]))]
            s.update(summarize(per_token, z["seq"].tolist(), n_boot, rng))
        make_figures(s, report["layers"], report["args"]["model"], name, ds["n_tokens"], ds["n_seqs"], d)
    (d / "results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

def evaluate_set(name, adapter, lens, frame, seqs, n_pos, layers, rng, checks, save):
    per_token, seq_of, times = [], [], []
    dev = _device(adapter)
    for s, ids in enumerate(tqdm(seqs, desc=name, unit="séq")):
        ids = ids.to(dev)
        positions = sample_positions(rng, ids.shape[1], n_pos)
        with torch.no_grad():
            trace = _forward_trace(adapter, ids, keep=ids.shape[1])     # [n_layers, L, H]
        lex = lex_trace(frame, ids)
        if "alignment" not in checks:
            require("alignment", check_alignment(trace, lex, positions[:2], layers), checks, save)
        for pos in positions:
            t0 = time.perf_counter()
            with torch.no_grad():
                lp = readings(adapter, lens, trace, lex, pos, layers)
            times.append(time.perf_counter() - t0)
            per_token.append(token_metrics(lp, int(ids[0, pos + 1])))
            seq_of.append(s)
        del trace, lex
    require(f"final_layer/{name}", check_final(per_token), checks, save)
    return per_token, seq_of, times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--lens", default=None, help="défaut : lenses/<modèle>.pt")
    ap.add_argument("--datasets", nargs="+", default=["wikitext", "fineweb"], choices=["wikitext", "fineweb"])
    ap.add_argument("--wikitext-seqs", type=int, default=50)
    ap.add_argument("--wikitext-len", type=int, default=256)
    ap.add_argument("--wikitext-pos", type=int, default=8, help="positions par séquence")
    ap.add_argument("--fineweb-pos", type=int, default=25, help="positions par séquence de validation")
    ap.add_argument("--calib-skip-docs", type=int, default=1000, help="documents FineWeb sautés (validation du lens)")
    ap.add_argument("--calib-docs", type=int, default=3000)
    ap.add_argument("--samples", type=int, default=None, help="échantillons lexframe (défaut lexframe : 64)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pilot", action="store_true", help="5 séquences par jeu + estimation du temps total")
    ap.add_argument("--skip-repro", action="store_true", help="saute le contrôle de reproduction")
    ap.add_argument("--out", default=None, help="défaut : results/compare_readings/<horodatage>")
    ap.add_argument("--replot", default=None, metavar="DOSSIER",
                    help="régénère seulement les figures depuis DOSSIER/results.json (aucun calcul)")
    args = ap.parse_args()

    if args.replot:
        replot(Path(args.replot), args.bootstrap, args.seed)
        return

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out or Path("results") / "compare_readings" / (timestamp() + ("_pilot" if args.pilot else "")))
    out.mkdir(parents=True, exist_ok=True)
    report = {"args": vars(args), "checks": {}, "datasets": {}}
    checks = report["checks"]

    def save():
        (out / "results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    adapter = ModelFactory.load_class(name=args.model, quant=None)
    lens = TunedLens.load(args.lens or f"lenses/{args.model}.pt", adapter)
    n = adapter.num_layers
    layers = list(lens.layers) + [n - 1]            # plage du tuned lens + dernière couche
    report["layers"] = layers
    train_meta = lens.meta.get("train", {})
    ds_name = train_meta.get("dataset", "HuggingFaceFW/fineweb")
    ds_subset = train_meta.get("subset", "sample-10BT")
    tqdm.write(f"{args.model} : {n} couches, comparées : {layers}")

    # Lexframe, calibré sur FineWeb
    t0 = time.perf_counter()
    frame = lf.Frame(adapter.model, adapter.tokenizer).config(progress=True)   # barre tqdm de lexframe
    if args.samples is not None:
        frame = frame.config(samples=args.samples)
    texts = fineweb_texts(ds_name, ds_subset, args.calib_skip_docs, args.calib_docs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = frame.calibrate(texts)
    report["lexframe"] = {"version": getattr(lf, "__version__", "?"),
                          "calibration_s": time.perf_counter() - t0,
                          "calibration_texts": f"{ds_name}/{ds_subset} docs "
                                               f"{args.calib_skip_docs}..{args.calib_skip_docs + args.calib_docs}"}
    checks["calibration"] = {"ok": True, "warnings": [str(w.message) for w in caught]}
    del texts

    # Jeux d'évaluation
    sets = {}
    if "wikitext" in args.datasets:
        n_seq = 5 if args.pilot else args.wikitext_seqs
        sets["wikitext"] = (wikitext_sequences(adapter.tokenizer, n_seq, args.wikitext_len), args.wikitext_pos)
    if "fineweb" in args.datasets or not args.skip_repro:
        seq_len = train_meta.get("seq_len", 2048)
        saved = lens.meta.get("eval", {}).get("logit", {})
        n_val = saved["n_tokens"] // (seq_len - 2) if saved else 16
        val = load_sequences(adapter.tokenizer, n_val, seq_len, ds_name, ds_subset)
        if not args.skip_repro:
            require("reproduction", check_reproduction(adapter, lens, val), checks, save)
        if "fineweb" in args.datasets:
            sets["fineweb"] = (val[:5] if args.pilot else val, args.fineweb_pos)

    for name, (seqs, n_pos) in sets.items():
        per_token, seq_of, times = evaluate_set(name, adapter, lens, frame, seqs, n_pos,
                                                layers, rng, checks, save)
        summary = summarize(per_token, seq_of, args.bootstrap, rng)
        report["datasets"][name] = {
            "n_seqs": len(seqs), "n_tokens": len(per_token),
            "seconds_per_token": float(np.mean(times)), "summary": summary,
        }
        np.savez_compressed(out / f"per_token_{name}.npz", seq=np.array(seq_of),
                            **{k.replace("/", "__"): np.stack([t[k] for t in per_token]) for k in per_token[0]})
        make_figures(summary, layers, args.model, name, len(per_token), len(seqs), out)
        save()
        tqdm.write(f"{name} : {len(per_token)} tokens, {np.mean(times):.2f} s / token")

    rows = qualitative(adapter, lens, frame, layers)
    report["qualitative"] = rows
    (out / "qualitative.md").write_text(qualitative_md(rows), encoding="utf-8")

    if args.pilot:
        est = {}
        for name, d in report["datasets"].items():
            full = (args.wikitext_seqs * args.wikitext_pos if name == "wikitext"
                    else n_val * args.fineweb_pos)
            est[name] = d["seconds_per_token"] * full / 60
        report["pilot_estimate_min"] = est
        tqdm.write("Estimation production (lectures seules, minutes) : "
                   + ", ".join(f"{k} {v:.0f}" for k, v in est.items()))
    save()
    tqdm.write(f"Résultats : {out}")


if __name__ == "__main__":
    main()
