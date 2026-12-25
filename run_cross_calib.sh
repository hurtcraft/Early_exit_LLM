#!/usr/bin/env bash
# Calibration croisée de LexFrame (facteur 2 du papier : calibrer sur le même domaine).
#
# Refait la comparaison des 4 lens avec LexFrame calibré sur WikiText-103 train au lieu
# de FineWeb (même budget : lexframe tire 1024 blocs de 256 tokens). Tuned et Jacobian
# lens sont inchangés : ils sont recalculés à l'identique et servent de contrôle.
# Avec results/paper/ (calibration FineWeb), on obtient le tableau 2 x 2 :
#     calibration {FineWeb, WikiText} x lecture {WikiText, FineWeb}.
#
# Prérequis (produits par run_paper.sh) : lenses/<modèle>-all.pt, lenses/<modèle>-jacobian.pt
# Durée sur une A5000 : ~10 min (2B) + ~25 min (4B). Pas de chronométrage.
#
# Usage :
#   ./run_cross_calib.sh          # 2b puis 4b
#   ./run_cross_calib.sh 2b       # seulement ce modèle
# Se relance dans une session tmux "cross" :  tmux attach -t cross
# Sorties : results/paper_calib_wikitext/<modèle>/  ; journaux : logs/cross/
set -euo pipefail
cd "$(dirname "$0")"
SCRIPT="$(basename "$0")"
SESSION="cross"
PYTHON="${PYTHON:-python}"
CALIB_DOCS="${CALIB_DOCS:-3000}"
RESULTS="results/paper_calib_wikitext"
ALL_PRESETS=(2b 4b)

model_of() {
    case "$1" in
        2b) echo "qwen3.5-2b" ;;
        4b) echo "qwen3.5-4b" ;;
        *)  return 1 ;;
    esac
}

PRESETS=("$@")
if [ ${#PRESETS[@]} -eq 0 ]; then PRESETS=("${ALL_PRESETS[@]}"); fi
for p in "${PRESETS[@]}"; do
    model_of "$p" >/dev/null || { echo "Préréglage inconnu : $p (attendu : ${ALL_PRESETS[*]})" >&2; exit 1; }
done

# vérifie les lens avant de lancer quoi que ce soit (un fichier tronqué fait quelques Mo)
for p in "${PRESETS[@]}"; do
    m="$(model_of "$p")"
    for f in "lenses/$m-all.pt" "lenses/$m-jacobian.pt"; do
        if [ ! -f "$f" ]; then
            echo "Fichier absent : $f (lancer run_paper.sh d'abord)" >&2; exit 1
        fi
        size=$(wc -c < "$f")
        if [ "$size" -lt 50000000 ]; then
            echo "Fichier suspect (trop petit, $size octets) : $f" >&2; exit 1
        fi
    done
done

# --- hors tmux : se relance dans une session tmux et rend la main -------------
if [ -z "${TMUX:-}" ] && [ "${CROSS_INNER:-}" != "1" ]; then
    command -v tmux >/dev/null || { echo "tmux introuvable" >&2; exit 1; }
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
        echo "Session '$SESSION' déjà ouverte : tmux attach -t $SESSION" >&2
        echo "(ou la fermer : tmux kill-session -t $SESSION)" >&2
        exit 1
    fi
    mkdir -p logs/cross
    log="logs/cross/$(date +%Y%m%d_%H%M%S).log"
    env_vars="CROSS_INNER=1 PYTHON=$(printf '%q' "$PYTHON") CALIB_DOCS=$(printf '%q' "$CALIB_DOCS")"
    cmd="$env_vars bash $(printf '%q' "./$SCRIPT") ${PRESETS[*]} 2>&1 | tee -a $(printf '%q' "$log"); exec bash"
    tmux new-session -d -s "$SESSION" -c "$PWD" "bash -c $(printf '%q' "$cmd")"
    echo "Lancé dans tmux : tmux attach -t $SESSION"
    echo "Journal         : $log"
    exit 0
fi

# --- calcul -------------------------------------------------------------------------
T_ALL=$(date +%s)
STAMP="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs/cross "$RESULTS"
echo "=== Calibration croisée : LexFrame calibré sur WikiText-103 train ($CALIB_DOCS articles) : ${PRESETS[*]} ==="

i=0
for p in "${PRESETS[@]}"; do
    i=$(( i + 1 ))
    model="$(model_of "$p")"
    out="$RESULTS/$model"
    echo
    echo "################################################################################"
    echo "##  [$i/${#PRESETS[@]}]  $model : calibration WikiText + comparaison des 4 lens -> $out/"
    echo "##  début $(date '+%F %T')   (lancé depuis $(( ($(date +%s) - T_ALL) / 60 )) min)"
    echo "################################################################################"
    if [ -f "$out/DONE" ]; then
        echo "  déjà faite : étape sautée (supprimer $out/DONE pour la refaire)"
        continue
    fi
    t=$(date +%s)
    log="logs/cross/${STAMP}_${model}.log"
    # contrôle de reproduction gardé : mêmes tirages de positions que results/paper/ (appariement)
    $PYTHON compare_readings.py --model "$model" \
        --lens "lenses/$model-all.pt" --jacobian "lenses/$model-jacobian.pt" \
        --calib-source wikitext --calib-docs "$CALIB_DOCS" --timing-tokens 0 \
        --out "$out" 2>&1 | tee "$log" \
        || { echo "!! $model en échec (journal : $log)" >&2; exit 1; }
    date '+%F %T' > "$out/DONE"
    echo "  -> terminé $(date '+%F %T') ($(( ($(date +%s) - t) / 60 )) min)"
done

echo
echo "=== Terminé $(date '+%F %T') ($(( ($(date +%s) - T_ALL) / 60 )) min) ==="
echo "Rapatrier : $RESULTS/   puis, sur le laptop :"
echo "  python paper/make_figures.py <results/paper> <results/paper_calib_wikitext>"
