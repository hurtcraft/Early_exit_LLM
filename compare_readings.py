"""Logit lens vs tuned lens vs Jacobian lens vs lexframe : lisent-ils la même chose ?

Pour des tokens tirés de textes jamais vus par aucun lens, à chaque couche de la
plage du tuned lens (avec un lens « -all » : toutes les couches) + la dernière,
chaque lens donne une distribution sur le vocabulaire. On mesure :
  A. accord entre lens, deux à deux : divergence de Jensen-Shannon, accord top-1,
     recouvrement des top-10 (Jaccard) ;
  B. chaque lens vs la sortie finale du modèle : KL(finale || lens), JS(finale, lens),
     accord top-1, top-10, log10 du rang du top-1 final dans le lens ;
  C. entropie croisée sur le vrai token suivant.
  D. temps (passe séparée, --timing-tokens tokens WikiText) : lecture d'UNE couche par
     chaque lens (ms, médiane), et temps cumulé du modèle jusqu'à chaque bloc pour
     générer un token avec le cache -> figure tradeoff_<jeu>.png (précision vs temps).

Jacobian lens (Gurnee et al., 2026) : matrices J_l ajustées par fit_jacobian_lens.py
(lexframe.baselines.JacobianLens), lecture lm_head(norm(J h)). Chez lexframe J_l
s'applique à l'entrée du bloc l : couche i ici (sortie du bloc i) -> J[i + 1] ;
dernière couche : identité. Contrôle : mêmes lectures que lexframe.baselines.
Moyennes par couche, IC 95 % par bootstrap sur les séquences (les positions d'une
même séquence ne sont pas indépendantes), différences appariées entre lens.

Jeux d'évaluation :
  wikitext : WikiText-103 test, séquences de --wikitext-len tokens (neutre).
  fineweb  : les séquences de validation FineWeb du tuned lens (même distribution
             que son entraînement, jamais vues).
Lexframe est calibré sur FineWeb (documents après la validation du tuned lens),
comme le tuned lens est entraîné sur FineWeb. Calibration croisée : --calib-source
wikitext calibre sur des articles de WikiText-103 train (même budget : lexframe tire
toujours 1024 blocs de 256 tokens répartis sur les textes fournis).

Numérotation : couche i = sortie du bloc i (convention de early_exit/layers.py).
Chez lexframe la couche 0 est l'embedding : couche i ici = trace[i + 1] lexframe.
Contrôles (le script s'arrête si l'un échoue) : états cachés identiques entre
lexframe et l'adapter, Jacobian lens identique à lexframe.baselines, dernière couche
identique pour tous les lens, reproduction des évaluations enregistrées dans le
fichier du tuned lens.

La calibration de lexframe est mise en cache (~/.cache/lexframe ou $LEXFRAME_CACHE) :
sur une nouvelle machine elle est refaite (de quelques minutes à ~35 min pour le 4B).

Usage :
  python compare_readings.py --pilot                  # 5 séquences / jeu, chronométrage
  python compare_readings.py                          # production
  python compare_readings.py --model qwen3.5-2b --lens lenses/qwen3.5-2b-all.pt \\
      --jacobian lenses/qwen3.5-2b-jacobian.pt --out results/paper/qwen3.5-2b
"""
import os
# GPU Intel (XPU) : allocations > 4 Go (cf. train_lens.py). Avant l'import de torch.
os.environ["UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS"] = "1"
os.environ["SYCL_PI_LEVEL_ZERO_USE_RELAXED_ALLOCATION_LIMITS"] = "1"

import argparse
import itertools
import json
import math
import re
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
from train_lens import load_sequences, stage

LENSES = ["logit", "tuned", "jacobian", "lexframe"]
# toutes les paires ; garde les noms des anciens résultats (logit-tuned, logit-lexframe, tuned-lexframe)
PAIRS = list(itertools.combinations(LENSES, 2))
COLORS = {"logit": "#eb6834", "tuned": "#2a78d6", "jacobian": "#8e44ad", "lexframe": "#00b894",
          "logit-tuned": "#6a4ce2", "logit-lexframe": "#f2a600", "tuned-lexframe": "#008a17",
          "logit-jacobian": "#c2185b", "tuned-jacobian": "#00838f", "jacobian-lexframe": "#8d6e63"}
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
TOL_JACOBIAN_JS = 5e-3  # contrôle 5 : JS max entre notre Jacobian lens et celui de lexframe.baselines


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


WIKI_HEADING = re.compile(r"^ = [^=].* = $")   # titre d'article WikiText (« = Titre = »)


def wikitext_texts(n: int) -> list:
    """n articles de WikiText-103 train (texte brut), pour la calibration croisée de
    lexframe. Disjoints des séquences d'évaluation, tirées de la partie test."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    articles, cur = [], []
    bar = tqdm(total=n, desc="articles WikiText train (calibration)", unit="article")
    for row in ds:
        line = row["text"]
        if WIKI_HEADING.match(line.rstrip("\n")) and cur:
            articles.append("".join(cur))
            bar.update(1)
            cur = []
            if len(articles) >= n:
                break
        cur.append(line)
    if cur and len(articles) < n:
        articles.append("".join(cur))
    bar.close()
    if len(articles) < n:
        raise RuntimeError(f"WikiText train : {len(articles)} articles < {n}")
    return articles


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


def jacobian_states(J: torch.Tensor, h: torch.Tensor, layers: list) -> torch.Tensor:
    """États [nL, H] lus par le Jacobian lens : J[l + 1] h (entrée du bloc l + 1 chez
    lexframe = sortie du bloc l ici) ; identité pour la dernière couche."""
    rows = [(h[j].float() @ J[l + 1].float().T).to(h.dtype) if l + 1 < J.shape[0] else h[j]
            for j, l in enumerate(layers)]
    return torch.stack(rows)


def readings(adapter, lens, J, trace, lex, pos: int, layers: list) -> dict:
    """Log-probabilités [n_layers, V] (float32) des quatre lens à la position pos."""
    h = trace[layers, pos]                                           # [nL, H]
    out = {
        "logit": adapter.get_logits(h),
        "tuned": adapter.get_logits(torch.stack([lens(h[j], l) for j, l in enumerate(layers)])),
        "jacobian": adapter.get_logits(jacobian_states(J, h, layers)),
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
        m[f"js_final/{name}"] = js(final.expand_as(x), x)
        m[f"top1_final/{name}"] = (x.argmax(-1) == top_final).float()
        rank = (x > x[:, top_final, None]).sum(-1).float() + 1
        m[f"log10rank_final/{name}"] = torch.log10(rank)
        m[f"top{TOPK}_final/{name}"] = (rank <= TOPK).float()
        m[f"ce/{name}"] = -x[:, target]
    return {k: v.detach().cpu().numpy().astype(np.float64) for k, v in m.items()}


# ---------- Temps ----------

def sync(dev: torch.device) -> None:
    """Attend la fin des calculs GPU (sinon on chronomètre le lancement, pas le calcul)."""
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "xpu":
        torch.xpu.synchronize(dev)


def read_one(name: str, adapter, lens, J, h: torch.Tensor, lex, pos: int, l: int) -> torch.Tensor:
    """Lecture d'UNE couche l par un lens, comme le ferait l'early exit : log-probabilités [1, V].
    h = sortie du bloc l à la position pos (calcul commun à tous les lens, non compté)."""
    if name == "logit":
        z = adapter.get_logits(h[None])
    elif name == "tuned":
        z = adapter.get_logits(lens(h, l)[None])
    elif name == "jacobian":
        z = adapter.get_logits(jacobian_states(J, h[None], [l]))
    else:   # lexframe : les 64 simulations des couches restantes sont faites ici (rien en cache)
        z = as_2d(lex.at(pos)[[l + 1]].logits())
    return F.log_softmax(z.float(), -1)


def decode_times(adapter, blocks, ids: torch.Tensor, pos: int, dev) -> tuple:
    """Un pas de génération avec le cache du préfixe ids[:pos + 1] : temps cumulés (ms)
    à la sortie de chaque bloc, et temps total (tête de sortie comprise)."""
    marks = []

    def mark(*_):          # renvoie None : ne modifie pas la sortie du bloc
        sync(dev)
        marks.append(time.perf_counter())

    with torch.no_grad():
        cache = adapter.model(input_ids=ids[:, :pos + 1], use_cache=True).past_key_values
        hooks = [b.register_forward_hook(mark) for b in blocks]
        try:
            sync(dev)
            t0 = time.perf_counter()
            adapter.model(input_ids=ids[:, pos + 1:pos + 2], past_key_values=cache, use_cache=True)
            sync(dev)
            t1 = time.perf_counter()
        finally:
            for hk in hooks:
                hk.remove()
    return [(m - t0) * 1e3 for m in marks], (t1 - t0) * 1e3


def quartiles(rows) -> dict:
    """rows : [n_points][n_mesures] -> médiane et quartiles par point."""
    a = [np.asarray(r, dtype=np.float64) for r in rows]
    return {"median": [float(np.median(x)) for x in a],
            "q25": [float(np.percentile(x, 25)) for x in a],
            "q75": [float(np.percentile(x, 75)) for x in a]}


def timing_pass(adapter, lens, J, frame, seqs: list, layers: list, n_tokens: int, rng) -> dict:
    """Temps de lecture de chaque lens à chaque couche (une couche à la fois) et temps du
    modèle pour un token, sur les mêmes tokens pour tous. Échauffement non chronométré."""
    dev = _device(adapter)
    blocks = frame._m.layers                  # blocs du modèle, trouvés par lexframe
    per_seq = max(1, -(-n_tokens // len(seqs)))
    picks = [(s, p) for s in range(len(seqs))
             for p in sample_positions(rng, seqs[s].shape[1], per_seq)][:n_tokens]
    read = {name: [[] for _ in layers] for name in LENSES}
    prefix, full, error = [], [], None
    bar = tqdm(total=len(picks), desc=f"chronométrage ({len(LENSES)} lens x {len(layers)} couches, une à la fois)",
               unit="token")
    for i, (s, pos) in enumerate(picks):
        ids = seqs[s].to(dev)
        with torch.no_grad():
            trace = _forward_trace(adapter, ids, keep=ids.shape[1])
            lex = lex_trace(frame, ids)
            if i == 0:   # échauffement : premiers appels plus lents (noyaux, allocations)
                for name in LENSES:
                    for l in layers:
                        read_one(name, adapter, lens, J, trace[l, pos], lex, pos, l)
        if i == 0:
            try:
                decode_times(adapter, blocks, ids, pos, dev)
            except Exception as e:   # mesure facultative : le reste de la passe continue
                error = f"{type(e).__name__}: {e}"
                tqdm.write(f"temps du modèle non mesuré ({error})")
        for name in LENSES:
            bar.set_postfix_str(name)
            for j, l in enumerate(layers):
                h = trace[l, pos]
                with torch.no_grad():
                    sync(dev)
                    t0 = time.perf_counter()
                    read_one(name, adapter, lens, J, h, lex, pos, l)
                    sync(dev)
                read[name][j].append((time.perf_counter() - t0) * 1e3)
        if error is None:
            marks, total = decode_times(adapter, blocks, ids, pos, dev)
            if len(marks) != adapter.num_layers:
                error = f"{len(marks)} blocs chronométrés au lieu de {adapter.num_layers}"
            else:
                prefix.append([marks[l] for l in layers])
                full.append(total)
        del trace, lex
        bar.update(1)
    bar.close()
    out = {"n_tokens": len(picks), "unit": "ms",
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
           "readout_ms": {name: quartiles(read[name]) for name in LENSES},
           "decode_error": error}
    if prefix:
        out["prefix_ms"] = quartiles(np.array(prefix).T)       # jusqu'à la sortie du bloc l
        out["full_ms"] = quartiles([full])                     # un token, modèle complet
    return out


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


def lens_trace(lens, ids: torch.Tensor):
    """État d'un lens de lexframe.baselines pour une séquence de token IDs."""
    try:
        return lens.state(ids[0].cpu())
    except (TypeError, ValueError):
        return lens.state(ids[0].tolist())


def check_jacobian(adapter, J, ids, trace, positions: list, layers: list) -> dict:
    """Contrôle 5 : notre Jacobian lens (J[i + 1] sur la sortie du bloc i) donne les
    mêmes distributions que lexframe.baselines.JacobianLens avec les mêmes matrices
    (vérifie la correspondance des numéros de couche)."""
    from lexframe.baselines import JacobianLens
    ref = JacobianLens(adapter.model, adapter.tokenizer)
    ref.jacobian = J
    state = lens_trace(ref, ids)
    worst = 0.0
    for pos in positions:
        h = trace[layers, pos]
        ours = F.log_softmax(adapter.get_logits(jacobian_states(J, h, layers)).float(), -1)
        theirs = F.log_softmax(as_2d(state[[l + 1 for l in layers], pos].logits()).to(h.device).float(), -1)
        worst = max(worst, js(ours, theirs).max().item())
    return {"max_js": worst, "ok": worst <= TOL_JACOBIAN_JS}


def check_final(per_token: dict) -> dict:
    """Contrôle 2 : à la dernière couche, tous les lens donnent la sortie du modèle.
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
    for metric in ("kl_final", "js_final", "top1_final", f"top{TOPK}_final", "log10rank_final", "ce"):
        if f"{metric}/logit" not in keys:
            continue
        for a, b in PAIRS:
            if f"{metric}/{a}" not in keys or f"{metric}/{b}" not in keys:
                continue
            diff = seq_means([t[f"{metric}/{b}"] - t[f"{metric}/{a}"] for t in per_token])
            out[f"diff/{metric}/{b}-minus-{a}"] = stats(diff)
    return out


# ---------- Figures ----------

MAIN_PANELS = [   # tout par rapport à la baseline (modèle complet)
    ("kl_final", LENSES, "KL(full model ‖ lens) (nats)",
     "Distribution gap to the full model (lower = closer)"),
    ("js_final", LENSES, "JS(full model, lens) (nats)",
     "Symmetric gap to the full model, JS (lower = closer)"),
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
    shape, size = ((2, 2), (13, 9)) if len(panels) <= 4 else ((2, 3), (19, 9))
    _plot_panels(summary, layers, panels, title, path, shape, size)


def plot_agreement(summary: dict, layers: list, title: str, path: Path):
    """Annexe : accord des lens entre eux, deux à deux."""
    _plot_panels(summary, layers, AGREEMENT_PANELS, title, path, (1, 3), (18, 5.2))


def _plot_panels(summary, layers, panels, title, path, shape, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(*shape, figsize=size, constrained_layout=True)
    for ax in np.ravel(axes)[len(panels):]:   # cases vides (5 panneaux sur une grille 2 x 3)
        ax.set_visible(False)
    for ax, (metric, series, ylabel, group) in zip(np.ravel(axes), panels):
        for s in series:
            name = f"{s[0]}-{s[1]}" if isinstance(s, tuple) else s
            if f"{metric}/{name}" not in summary:   # anciens résultats sans Jacobian lens
                continue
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
        baseline = {"kl_final": 0.0, "js_final": 0.0, "top1_final": 1.0, f"top{TOPK}_final": 1.0,
                    "ce": float(np.exp(summary["ce/logit"]["mean"][-1]))}.get(metric)
        if baseline is not None:
            ax.axhline(baseline, color=INK_2, linestyle="--", linewidth=1.2,
                       label=f"baseline (full model{f', {baseline:.1f}' if metric == 'ce' else ''})")
        if metric == "ce":
            ax.set_yscale("log")
        if metric in ("js", "kl_final", "js_final"):
            ax.set_yscale("symlog", linthresh=1e-2)
            ax.set_ylim(bottom=0)          # divergences >= 0
        if metric.startswith(("top", "jaccard")):
            ax.set_ylim(-0.02, 1.02)
        ax.set_title(group, fontsize=10, color=INK, loc="left")
        ax.set_ylabel(ylabel, color=INK)
        ax.set_xlabel("layer (output of block i)", color=INK)
        ax.set_xticks(layers if len(layers) <= 16 else layers[::2] + ([layers[-1]] if len(layers) % 2 == 0 else []))
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.margins(x=0.12)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(title, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tradeoff(report: dict, name: str, path: Path):
    """Précision vs temps : (a) temps de lecture d'une couche par lens ; (b, c) accord
    top-1 et KL avec le modèle complet en fonction du temps total pour obtenir la
    lecture de la couche l (modèle jusqu'au bloc l + lecture). Un point = une couche."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T, s, layers = report["timing"], report["datasets"][name]["summary"], report["layers"]
    has_prefix = "prefix_ms" in T
    full = T["full_ms"]["median"][0] if has_prefix else None
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), constrained_layout=True)

    ax = axes[0]
    for lens_name in LENSES:
        r = T["readout_ms"][lens_name]
        ax.fill_between(layers, r["q25"], r["q75"], color=COLORS[lens_name], alpha=0.15, linewidth=0)
        ax.plot(layers, r["median"], color=COLORS[lens_name], linewidth=2, marker="o", markersize=4, label=lens_name)
    if full is not None:
        ax.axhline(full, color=INK_2, linestyle="--", linewidth=1.2, label=f"full model, one token ({full:.0f} ms)")
    ax.set_yscale("log")
    ax.set_xlabel("layer read (output of block i)", color=INK)
    ax.set_ylabel("readout time (ms, median, log scale)", color=INK)
    ax.set_title("Cost of reading one layer (lower = cheaper)", fontsize=10, color=INK, loc="left")

    for ax, metric, ylabel, title in (
            (axes[1], "top1_final", "Fraction of tokens", "Top-1 agreement vs time to get the reading"),
            (axes[2], "kl_final", "KL(full model ‖ lens) (nats)", "KL vs time to get the reading")):
        for lens_name in LENSES:
            x = np.array(T["readout_ms"][lens_name]["median"])
            if has_prefix:
                x = x + np.array(T["prefix_ms"]["median"])
            ax.plot(x, s[f"{metric}/{lens_name}"]["mean"], color=COLORS[lens_name], linewidth=2,
                    marker="o", markersize=4, label=lens_name)
        if full is not None:
            ax.axvline(full, color=INK_2, linestyle="--", linewidth=1.2, label="full model, one token")
            ax.plot([full], [1.0 if metric == "top1_final" else 0.0], marker="*", markersize=14,
                    color=INK, linestyle="none", label="full model")
        ax.set_xscale("log")
        if metric == "kl_final":
            ax.set_yscale("symlog", linthresh=1e-2)
            ax.set_ylim(bottom=0)
        else:
            ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(("model up to layer l + readout" if has_prefix else "readout only") + " (ms, log scale)",
                      color=INK)
        ax.set_ylabel(ylabel, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")

    for ax in axes:
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{report['args']['model']}: accuracy vs time ({name}, {T['n_tokens']} tokens timed, "
                 f"{T['device']}, one point per layer)", color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------- Qualitatif ----------

def qualitative(adapter, lens, J, frame, layers: list, k: int = 5) -> list:
    tok = adapter.tokenizer
    dev = _device(adapter)
    rows = []
    for prompt in tqdm(PROMPTS, desc="exemples qualitatifs", unit="prompt"):
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad():
            trace = _forward_trace(adapter, ids, keep=ids.shape[1])
            lp = readings(adapter, lens, J, trace, lex_trace(frame, ids), ids.shape[1] - 1, layers)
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
                    for lens in LENSES if f"log10rank_final__{lens}" in z}
            per_token = [{k: v[i] for k, v in topk.items()} for i in range(len(z["seq"]))]
            s.update(summarize(per_token, z["seq"].tolist(), n_boot, rng))
        make_figures(s, report["layers"], report["args"]["model"], name, ds["n_tokens"], ds["n_seqs"], d)
        if "timing" in report:
            plot_tradeoff(report, name, d / f"tradeoff_{name}.png")
    (d / "results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

def evaluate_set(name, adapter, lens, J, frame, seqs, n_pos, layers, rng, checks, save):
    per_token, seq_of, times = [], [], []
    dev = _device(adapter)
    bar = tqdm(total=len(seqs) * n_pos, desc=f"lectures {name} ({len(seqs)} séq x {n_pos} positions)",
               unit="token")
    for s, ids in enumerate(seqs):
        ids = ids.to(dev)
        positions = sample_positions(rng, ids.shape[1], n_pos)
        bar.set_postfix_str(f"séquence {s + 1}/{len(seqs)}")
        with torch.no_grad():
            trace = _forward_trace(adapter, ids, keep=ids.shape[1])     # [n_layers, L, H]
        lex = lex_trace(frame, ids)
        if "alignment" not in checks:
            require("alignment", check_alignment(trace, lex, positions[:2], layers), checks, save)
        if "jacobian" not in checks:
            with torch.no_grad():
                require("jacobian", check_jacobian(adapter, J, ids, trace, positions[:2], layers), checks, save)
        for pos in positions:
            t0 = time.perf_counter()
            with torch.no_grad():
                lp = readings(adapter, lens, J, trace, lex, pos, layers)
            times.append(time.perf_counter() - t0)
            per_token.append(token_metrics(lp, int(ids[0, pos + 1])))
            seq_of.append(s)
            bar.update(1)
        del trace, lex
    bar.close()
    require(f"final_layer/{name}", check_final(per_token), checks, save)
    return per_token, seq_of, times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--lens", default=None, help="défaut : lenses/<modèle>.pt")
    ap.add_argument("--jacobian", default=None, help="défaut : lenses/<modèle>-jacobian.pt (fit_jacobian_lens.py)")
    ap.add_argument("--datasets", nargs="+", default=["wikitext", "fineweb"], choices=["wikitext", "fineweb"])
    ap.add_argument("--wikitext-seqs", type=int, default=50)
    ap.add_argument("--wikitext-len", type=int, default=256)
    ap.add_argument("--wikitext-pos", type=int, default=8, help="positions par séquence")
    ap.add_argument("--fineweb-pos", type=int, default=25, help="positions par séquence de validation")
    ap.add_argument("--calib-skip-docs", type=int, default=1000, help="documents FineWeb sautés (validation du lens)")
    ap.add_argument("--calib-docs", type=int, default=3000)
    ap.add_argument("--calib-source", choices=["fineweb", "wikitext"], default="fineweb",
                    help="textes de calibration de lexframe : FineWeb (défaut) ou WikiText-103 train "
                         "(calibration croisée ; l'évaluation WikiText lit la partie test)")
    ap.add_argument("--samples", type=int, default=None, help="échantillons lexframe (défaut lexframe : 64)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pilot", action="store_true", help="5 séquences par jeu + estimation du temps total")
    ap.add_argument("--skip-repro", action="store_true", help="saute le contrôle de reproduction")
    ap.add_argument("--timing-tokens", type=int, default=40,
                    help="tokens chronométrés (lecture couche par couche) ; 0 = pas de chronométrage")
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

    t_start = time.perf_counter()
    n_timing = min(args.timing_tokens, 5) if args.pilot else args.timing_tokens
    n_stages = 4 + (not args.skip_repro) + len(args.datasets) + (n_timing > 0)
    k = iter(range(1, n_stages + 1))

    lens_file = args.lens or f"lenses/{args.model}.pt"
    jac_file = args.jacobian or f"lenses/{args.model}-jacobian.pt"
    for f in (lens_file, jac_file):
        if not Path(f).exists():
            sys.exit(f"fichier absent : {f} (train_lens.py / fit_jacobian_lens.py d'abord)")

    stage(next(k), n_stages, f"comparaison {args.model} : chargement du modèle, du tuned lens et du Jacobian lens")
    adapter = ModelFactory.load_class(name=args.model, quant=None)
    lens = TunedLens.load(lens_file, adapter)
    jac = torch.load(jac_file, map_location="cpu", weights_only=True)
    if jac.get("model") not in (None, args.model):
        sys.exit(f"{jac_file} : Jacobian lens de {jac['model']}, pas de {args.model}")
    J = jac["jacobian"].to(_device(adapter))     # [n_layers, H, H] en float16
    n = adapter.num_layers
    if J.shape != (n, _hidden_size(adapter), _hidden_size(adapter)):
        sys.exit(f"{jac_file} : forme {tuple(J.shape)} incompatible avec {args.model}")
    layers = list(lens.layers) + [n - 1]            # plage du tuned lens + dernière couche
    report["layers"] = layers
    report["lens_files"] = {"tuned": lens_file, "jacobian": jac_file,
                            "jacobian_fit": {k_: v for k_, v in jac.items() if k_ != "jacobian"}}
    train_meta = lens.meta.get("train", {})
    ds_name = train_meta.get("dataset", "HuggingFaceFW/fineweb")
    ds_subset = train_meta.get("subset", "sample-10BT")
    tqdm.write(f"{args.model} : {n} couches, comparées : {layers}")

    # Lexframe, calibré sur FineWeb (défaut) ou WikiText-103 train (--calib-source wikitext)
    src_name = "articles WikiText-103 train" if args.calib_source == "wikitext" else "documents FineWeb"
    stage(next(k), n_stages, f"comparaison {args.model} : calibration de LexFrame "
                             f"({args.calib_docs} {src_name} ; refaite si absente du cache, "
                             f"de quelques minutes à ~35 min)")
    t0 = time.perf_counter()
    frame = lf.Frame(adapter.model, adapter.tokenizer).config(progress=True)   # barre tqdm de lexframe
    if args.samples is not None:
        frame = frame.config(samples=args.samples)
    if args.calib_source == "wikitext":
        texts = wikitext_texts(args.calib_docs)
        calib_desc = f"Salesforce/wikitext/wikitext-103-raw-v1 train, first {args.calib_docs} articles"
    else:
        texts = fineweb_texts(ds_name, ds_subset, args.calib_skip_docs, args.calib_docs)
        calib_desc = (f"{ds_name}/{ds_subset} docs "
                      f"{args.calib_skip_docs}..{args.calib_skip_docs + args.calib_docs}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = frame.calibrate(texts)
    report["lexframe"] = {"version": getattr(lf, "__version__", "?"),
                          "calibration_s": time.perf_counter() - t0,
                          "calibration_source": args.calib_source,
                          "calibration_texts": calib_desc}
    checks["calibration"] = {"ok": True, "warnings": [str(w.message) for w in caught]}
    tqdm.write(f"calibration : {(time.perf_counter() - t0) / 60:.1f} min")
    del texts

    # Jeux d'évaluation
    stage(next(k), n_stages, f"comparaison {args.model} : chargement des textes d'évaluation ({', '.join(args.datasets)})")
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
            stage(next(k), n_stages, f"comparaison {args.model} : contrôle de reproduction du tuned lens "
                                     f"({len(val)} séquences de validation)")
            require("reproduction", check_reproduction(adapter, lens, val), checks, save)
        if "fineweb" in args.datasets:
            sets["fineweb"] = (val[:5] if args.pilot else val, args.fineweb_pos)

    for name, (seqs, n_pos) in sets.items():
        stage(next(k), n_stages, f"comparaison {args.model} : lectures des 4 lens sur {name} "
                                 f"({len(seqs) * n_pos} tokens x {len(layers)} couches)")
        per_token, seq_of, times = evaluate_set(name, adapter, lens, J, frame, seqs, n_pos,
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

    if n_timing > 0:
        timed = "wikitext" if "wikitext" in sets else next(iter(sets))
        stage(next(k), n_stages, f"comparaison {args.model} : chronométrage des lectures "
                                 f"({n_timing} tokens {timed}, chaque lens, chaque couche, une à la fois)")
        report["timing"] = timing_pass(adapter, lens, J, frame, sets[timed][0], layers, n_timing, rng)
        report["timing"]["dataset"] = timed
        save()
        for name in report["datasets"]:
            plot_tradeoff(report, name, out / f"tradeoff_{name}.png")
        r = report["timing"]["readout_ms"]
        tqdm.write("lecture d'une couche (ms, médiane sur les couches) : "
                   + ", ".join(f"{n_} {np.median(r[n_]['median']):.1f}" for n_ in LENSES)
                   + (f" ; modèle complet (un token) {report['timing']['full_ms']['median'][0]:.1f}"
                      if "full_ms" in report["timing"] else ""))

    stage(next(k), n_stages, f"comparaison {args.model} : exemples qualitatifs et sauvegarde")
    rows = qualitative(adapter, lens, J, frame, layers)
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
    report["total_min"] = (time.perf_counter() - t_start) / 60
    save()
    tqdm.write(f"Résultats : {out} ({report['total_min']:.0f} min au total)")


if __name__ == "__main__":
    main()
