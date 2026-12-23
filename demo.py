"""Démo interactive : distribution de probabilité de chaque couche, token par token,
avec une stratégie d'early exit au choix, côte à côte logit lens / tuned lens.

Fenêtre « Stratégie » : choisir la stratégie et ses paramètres, puis « Appliquer »
(régénère les réponses de la question courante).

Fenêtre principale : taper une question puis Entrée. Deux générations greedy
indépendantes avec la même stratégie : à gauche elle lit les couches au logit
lens, à droite au tuned lens. Chaque token est pris à la couche de sortie de la
stratégie (toutes les couches restent calculées pour l'affichage) ; les deux
réponses peuvent donc différer.
    ← / →  (ou boutons ◀ ▶)  : token précédent / suivant
    ↑ / ↓  (ou ▲ ▼, curseur) : couche suivante / précédente
    e / t                    : couche de sortie du token (logit / tuned lens)

Usage (depuis la racine du projet) :
    python demo.py
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.widgets import Button, RadioButtons, Slider, TextBox

from early_exit.generate import _eos_ids
from early_exit.layers import LayerTracer, _project_layers, _run_layers
from early_exit.lens import TunedLens
from early_exit.models.factory import ModelFactory
from early_exit.strategies.AlwaysExitStrategy import AlwaysExitStrategy
from early_exit.strategies.CosineExitStrategy import CosineExitStrategy
from early_exit.strategies.EntropyExitStrategy import EntropyStrategy
from early_exit.strategies.NoExitStrategy import NoExitStrategy
from early_exit.strategies.StableTokenStrategy import StableTokenStrategy
from early_exit.utils import strategy_params

MODEL = "qwen3.5-2b"
TOP_K = 10
MAX_NEW_TOKENS = 20
LENS_PATH = Path("lenses") / f"{MODEL}.pt"

# les flèches servent à la navigation : on les retire des raccourcis matplotlib
plt.rcParams["keymap.back"] = []
plt.rcParams["keymap.forward"] = []

if not LENS_PATH.exists():
    raise SystemExit(f"Tuned lens introuvable : {LENS_PATH} (lancer train_lens.py pour {MODEL})")

adapter = ModelFactory.load_class(MODEL)
TUNED = TunedLens.load(LENS_PATH, adapter)
tok = adapter.tokenizer
N_LAYERS = adapter.num_layers
LAST = N_LAYERS - 1

ORANGE, BLUE = "#eb6834", "#2a78d6"
# côté -> (titre, lens, couleur du marqueur de sortie, touche « aller à la sortie »)
SIDES = {
    "logit": ("logit lens", None, "#c0392b", "e"),
    "tuned": ("tuned lens", TUNED, "#7b3fb5", "t"),
}

# nom affiché -> (classe, paramètres utilisés, (min, max, défaut) du seuil)
STRATEGIES = {
    "Aucune (baseline)": (NoExitStrategy, [], None),
    "Entropy":           (EntropyStrategy, ["threshold", "min_layer", "patience"], (0.01, 1.0, 0.1)),
    "StableToken":       (StableTokenStrategy, ["threshold", "min_layer", "patience"], (0.05, 1.0, 0.9)),
    "Cosine":            (CosineExitStrategy, ["threshold", "min_layer", "patience"], (0.5, 1.0, 0.93)),
    "Always":            (AlwaysExitStrategy, ["layer"], None),
}


def show_token(t: int) -> str:
    return repr(tok.decode([t], clean_up_tokenization_spaces=False))[1:-1]


@torch.inference_mode()
def generate(question: str, strategy, lens) -> dict:
    """Génération greedy avec early exit, couches lues avec `lens` (None = logit
    lens) par la stratégie comme par l'affichage. Chaque token est l'argmax de la
    couche de sortie. Pour chaque token et chaque couche : top-k et proba du token
    émis ; plus la couche de sortie et le token de la dernière couche."""
    adapter.lens = lens                 # lu par _run_layers et _project_layers
    input_ids = adapter.prepare_inputs(question)["input_ids"]
    eos = _eos_ids(adapter)
    tracer = LayerTracer(adapter)
    new_ids = input_ids
    out = {k: [] for k in ("tokens", "top_p", "top_i", "p_chosen", "exit", "final")}

    for _ in range(MAX_NEW_TOKENS):
        trace = tracer.step(new_ids)                                   # [L, 1, H]
        _, exit_layer, _ = _run_layers(adapter, strategy, trace)       # même moteur que les benchmarks
        logits = _project_layers(adapter, trace, 0)[:, 0].float()      # [L, V]
        probs = torch.softmax(logits, dim=-1)
        next_id = probs[exit_layer].argmax().item()

        p, i = probs.topk(TOP_K, dim=-1)                               # [L, K]
        out["tokens"].append(next_id)
        out["top_p"].append(p.cpu())
        out["top_i"].append(i.cpu())
        out["p_chosen"].append(probs[:, next_id].cpu())                # [L]
        out["exit"].append(exit_layer)
        out["final"].append(probs[-1].argmax().item())

        if next_id in eos:
            break
        new_ids = torch.tensor([[next_id]], device=input_ids.device)

    adapter.lens = None
    for k in ("top_p", "top_i", "p_chosen"):
        out[k] = torch.stack(out[k])
    return out


# ---------- Fenêtre « Stratégie » ----------

sfig = plt.figure("Stratégie", figsize=(5, 6))
radio = RadioButtons(sfig.add_axes([0.05, 0.58, 0.9, 0.38]), list(STRATEGIES), active=0)
# nom -> (libellé, min, max, défaut, entier ?, ordonnée de la ligne)
PARAMS = {
    "threshold": ("threshold ", 0.01, 1.0, 0.1, False, 0.46),
    "min_layer": ("min_layer ", 0, LAST, N_LAYERS // 2, True, 0.38),
    "patience":  ("patience ", 1, 6, 2, True, 0.30),
    "layer":     ("couche ", 0, LAST, N_LAYERS // 2, True, 0.22),
}
sliders, entries = {}, {}


def fmt_param(name: str, v: float) -> str:
    return str(int(v)) if PARAMS[name][4] else f"{v:.3f}"


def link(name: str):
    """Curseur + zone de saisie synchronisés pour le paramètre `name`."""
    label, lo, hi, init, is_int, y = PARAMS[name]
    s = Slider(sfig.add_axes([0.30, y, 0.42, 0.04]), label, lo, hi, valinit=init,
               valstep=1 if is_int else None)
    s.valtext.set_visible(False)                     # la valeur est dans la zone de saisie
    e = TextBox(sfig.add_axes([0.76, y - 0.005, 0.18, 0.05]), "", initial=fmt_param(name, init))

    def on_slider(v):
        e.eventson = False                           # set_val déclencherait on_submit
        e.set_val(fmt_param(name, v))
        e.eventson = True

    def on_entry(text):
        try:
            v = float(text.replace(",", "."))
        except ValueError:
            on_slider(s.val)                         # saisie invalide : on remet la valeur
            return
        v = min(max(v, s.valmin), s.valmax)
        s.set_val(round(v) if is_int else v)

    s.on_changed(on_slider)
    e.on_submit(on_entry)
    sliders[name], entries[name] = s, e


for _name in PARAMS:
    link(_name)
btn_apply = Button(sfig.add_axes([0.3, 0.06, 0.4, 0.08]), "Appliquer")


def on_strategy(label: str):
    """Affiche les curseurs de la stratégie et recale la plage du seuil."""
    _, params, thr = STRATEGIES[label]
    for name, s in sliders.items():
        s.ax.set_visible(name in params)
        entries[name].ax.set_visible(name in params)
    if thr is not None:
        s = sliders["threshold"]
        s.valmin, s.valmax = thr[0], thr[1]
        s.ax.set_xlim(thr[0], thr[1])
        s.set_val(thr[2])
    sfig.canvas.draw_idle()


def build_strategy():
    cls, params, _ = STRATEGIES[radio.value_selected]
    kwargs = {}
    for name in params:
        v = sliders[name].val
        kwargs[name] = float(v) if name == "threshold" else int(v)
    return cls(**kwargs)


def strategy_label(strategy) -> str:
    params = strategy_params(strategy)
    name = params.pop("name")
    params.pop("verbose", None)
    args = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())
    return f"{name}({args})"


# ---------- Fenêtre principale ----------

fig = plt.figure("Distributions par couche", figsize=(16, 8))
axes = {"logit": fig.add_axes([0.05, 0.42, 0.42, 0.36]),     # place au-dessus pour le titre
        "tuned": fig.add_axes([0.55, 0.42, 0.42, 0.36])}
answer_txts = {"logit": fig.text(0.05, 0.29, "", fontsize=9, va="top", family="monospace"),
               "tuned": fig.text(0.55, 0.29, "", fontsize=9, va="top", family="monospace")}
ax_layer = fig.add_axes([0.10, 0.15, 0.66, 0.03])
ax_down = fig.add_axes([0.82, 0.135, 0.07, 0.06])
ax_up = fig.add_axes([0.90, 0.135, 0.07, 0.06])
ax_box = fig.add_axes([0.10, 0.05, 0.62, 0.06])
ax_prev = fig.add_axes([0.78, 0.05, 0.09, 0.06])
ax_next = fig.add_axes([0.88, 0.05, 0.09, 0.06])
strat_txt = fig.text(0.05, 0.97, "", fontsize=10, va="top")

layer_slider = Slider(ax_layer, "Couche ", 0, LAST, valinit=0, valstep=1)
exit_markers = {side: ax_layer.axvline(0, color=SIDES[side][2], lw=3, visible=False)
                for side in SIDES}
box = TextBox(ax_box, "Question ")
btn_prev = Button(ax_prev, "◀")
btn_next = Button(ax_next, "▶")
btn_down = Button(ax_down, "▼")
btn_up = Button(ax_up, "▲")

state = {"question": None, "res": None, "i": 0, "strategy": None}


def n_steps() -> int:
    """Nombre de positions navigables : la plus longue des deux réponses."""
    return max(len(r["tokens"]) for r in state["res"].values())


def draw_side(side: str, l: int):
    ax, txt = axes[side], answer_txts[side]
    name, lens, marker_color, _ = SIDES[side]
    res, i = state["res"][side], state["i"]
    ax.clear()
    tokens = res["tokens"]

    if i >= len(tokens):              # cette réponse est déjà terminée
        ax.set_axis_off()
        ax.set_title(f"{name.upper()}\nRéponse terminée ({len(tokens)} tokens)",
                     loc="left", fontsize=10, linespacing=1.4)
        exit_markers[side].set_visible(False)
    else:
        chosen, exit_layer = tokens[i], res["exit"][i]
        p, ids = res["top_p"][i, l].tolist(), res["top_i"][i, l].tolist()
        colors = [ORANGE if t == chosen else BLUE for t in ids]
        bars = ax.bar(range(TOP_K), p, color=colors)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in p], fontsize=8)
        ax.set_xticks(range(TOP_K), [show_token(t) for t in ids], rotation=35, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("probabilité")

        tag = f"'{show_token(chosen)}'"
        lines = [
            name.upper(),
            f"Token {i + 1}/{len(tokens)} : {tag}",
            f"Sortie : couche {exit_layer}/{LAST}",
        ]
        if res["final"][i] != chosen:
            lines.append(f"Baseline : '{show_token(res['final'][i])}'")
        no_translator = " (pas de translateur)" if lens is not None and l not in lens else ""
        lines += [f"Couche affichée : {l}{no_translator}",
                  f"p({tag}) = {res['p_chosen'][i, l]:.1%}"]
        ax.set_title("\n".join(lines), loc="left", fontsize=10, linespacing=1.4,
                     color=marker_color if l == exit_layer else "black")
        exit_markers[side].set_xdata([exit_layer, exit_layer])
        exit_markers[side].set_visible(True)

    # réponse complète, token courant entre crochets
    parts = [show_token(t) for t in tokens]
    if i < len(parts):
        parts[i] = f"[{parts[i]}]"
    mean_depth = sum(res["exit"]) / len(res["exit"]) / LAST
    txt.set_text(
        "Réponse : " + "\n".join(textwrap.wrap("".join(parts), 75))
        + f"\nSorties : {res['exit']}\nProfondeur moyenne : {mean_depth:.0%}"
    )


def draw():
    if state["res"] is None:
        for side in SIDES:
            axes[side].clear()
            axes[side].set_axis_off()
            exit_markers[side].set_visible(False)
        fig.canvas.draw_idle()
        return
    l = int(layer_slider.val)
    for side in SIDES:
        draw_side(side, l)
    fig.canvas.draw_idle()


def run(question: str):
    state["question"] = question
    state["strategy"] = build_strategy()
    strat_txt.set_text(f"Stratégie : {strategy_label(state['strategy'])}")
    for side in SIDES:
        axes[side].clear()
        axes[side].set_axis_off()
        answer_txts[side].set_text("Génération…")
    fig.canvas.draw()
    fig.canvas.flush_events()

    state["res"] = {side: generate(question, state["strategy"], SIDES[side][1]) for side in SIDES}
    state["i"] = 0
    reset_layer()
    draw()


def on_submit(question: str):
    question = question.strip()
    if not question or question == state["question"]:
        return
    box.stop_typing()                 # rend les flèches à la navigation
    run(question)


def on_apply(_):
    if state["question"]:
        run(state["question"])
    else:
        strat_txt.set_text(f"Stratégie : {strategy_label(build_strategy())}")
        fig.canvas.draw_idle()


def reset_layer():
    """Remet le curseur des couches à 0 (sans redessiner : l'appelant le fait)."""
    layer_slider.eventson = False
    layer_slider.set_val(0)
    layer_slider.eventson = True


def move(step: int):
    if state["res"] is None:
        return
    i = max(0, min(n_steps() - 1, state["i"] + step))
    if i != state["i"]:               # nouveau token : on repart de la couche 0
        state["i"] = i
        reset_layer()
        draw()


def set_layer(l: int):
    layer_slider.set_val(max(0, min(LAST, l)))   # déclenche draw via on_changed


def goto_exit(side: str):
    res = state["res"][side] if state["res"] is not None else None
    if res is not None and state["i"] < len(res["exit"]):
        set_layer(res["exit"][state["i"]])


def on_key(event):
    if box.capturekeystrokes:          # en train de taper la question
        return
    if event.key == "right":
        move(+1)
    elif event.key == "left":
        move(-1)
    elif event.key == "up":
        set_layer(int(layer_slider.val) + 1)
    elif event.key == "down":
        set_layer(int(layer_slider.val) - 1)
    else:
        for side, (_, _, _, key) in SIDES.items():
            if event.key == key:
                goto_exit(side)


radio.on_clicked(on_strategy)
btn_apply.on_clicked(on_apply)
box.on_submit(on_submit)
layer_slider.on_changed(lambda _: draw())
btn_prev.on_clicked(lambda _: move(-1))
btn_next.on_clicked(lambda _: move(+1))
btn_down.on_clicked(lambda _: set_layer(int(layer_slider.val) - 1))
btn_up.on_clicked(lambda _: set_layer(int(layer_slider.val) + 1))
fig.canvas.mpl_connect("key_press_event", on_key)

on_strategy(radio.value_selected)
strat_txt.set_text(f"Stratégie : {strategy_label(build_strategy())}")
draw()
plt.show()
