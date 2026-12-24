#!/usr/bin/env bash
# Pipeline complet du papier, modèle par modèle (2B puis 4B) :
#
#   étape 1  tuned lens, toutes les couches, 10M tokens FineWeb   train_lens.py         -> lenses/<m>-all.pt
#   étape 2  Jacobian lens (100 séquences FineWeb)                fit_jacobian_lens.py  -> lenses/<m>-jacobian.pt
#   étape 3  calibration de LexFrame + comparaison des 4 lens     compare_readings.py   -> results/paper/<m>/
#            (logit, tuned, Jacobian, LexFrame ; toutes les couches ; WikiText et FineWeb)
#            + chronométrage des lectures (précision vs temps : tradeoff_*.png)
#
# Une étape déjà faite (fichier de sortie présent) est sautée : le script peut être
# relancé après une coupure. Il s'arrête à la première erreur.
#
# Usage :
#   PILOT=1 ./run_paper.sh        # essai de toute la chaîne en petit (~30-60 min), sorties séparées
#   ./run_paper.sh                # production (~1 nuit), 2b puis 4b
#   ./run_paper.sh 4b             # seulement ces modèles
#
# Se relance dans une session tmux "paper" (survit à une coupure SSH) :
#   tmux attach -t paper          (détacher : Ctrl+B puis D)
# Journaux : logs/paper/<date>[_pilot].log (général) + un journal par étape et par modèle.
#
# Variables : PYTHON (défaut python), PILOT=1, TOKENS (défaut 1e7, pilote 2e5),
# JAC_SIZE (défaut 100, pilote 3), CALIB_DOCS (défaut 3000, pilote aussi : le cache sert ensuite).
set -euo pipefail
cd "$(dirname "$0")"
SCRIPT="$(basename "$0")"
SESSION="paper"
PYTHON="${PYTHON:-python}"
PILOT="${PILOT:-0}"
ALL_PRESETS=(2b 4b)

if [ "$PILOT" = "1" ]; then
    TOKENS="${TOKENS:-2e5}"; JAC_SIZE="${JAC_SIZE:-3}"
    # calibration complète aussi en pilote : lexframe la met en cache, la production la réutilise
    CALIB_DOCS="${CALIB_DOCS:-3000}"
    TAG="-pilot"; RESULTS="results/paper_pilot"; COMPARE_ARGS=(--pilot)
else
    TOKENS="${TOKENS:-1e7}"; JAC_SIZE="${JAC_SIZE:-100}"; CALIB_DOCS="${CALIB_DOCS:-3000}"
    TAG=""; RESULTS="results/paper"; COMPARE_ARGS=()
fi

model_of() {   # préréglage -> nom du modèle
    case "$1" in
        2b) echo "qwen3.5-2b" ;;
        4b) echo "qwen3.5-4b" ;;
        *)  return 1 ;;
    esac
}

PRESETS=("$@")
[ ${#PRESETS[@]} -eq 0 ] && PRESETS=("${ALL_PRESETS[@]}")
for p in "${PRESETS[@]}"; do
    model_of "$p" >/dev/null || { echo "Préréglage inconnu : $p (attendu : ${ALL_PRESETS[*]})" >&2; exit 1; }
done

# --- hors tmux : se relance dans une session tmux et rend la main -------------
if [ -z "${TMUX:-}" ] && [ "${PAPER_INNER:-}" != "1" ]; then
    command -v tmux >/dev/null || { echo "tmux introuvable" >&2; exit 1; }
    if tmux has-session -t "=$SESSION" 2>/dev/null; then
        echo "Session '$SESSION' déjà ouverte : tmux attach -t $SESSION" >&2
        echo "(ou la fermer : tmux kill-session -t $SESSION)" >&2
        exit 1
    fi
    mkdir -p logs/paper
    log="logs/paper/$(date +%Y%m%d_%H%M%S)$( [ "$PILOT" = "1" ] && echo _pilot || true ).log"
    env_vars="PAPER_INNER=1 PYTHON=$(printf '%q' "$PYTHON") PILOT=$(printf '%q' "$PILOT")"
    env_vars+=" TOKENS=$(printf '%q' "$TOKENS") JAC_SIZE=$(printf '%q' "$JAC_SIZE") CALIB_DOCS=$(printf '%q' "$CALIB_DOCS")"
    cmd="$env_vars bash $(printf '%q' "./$SCRIPT") ${PRESETS[*]} 2>&1 | tee -a $(printf '%q' "$log"); exec bash"
    tmux new-session -d -s "$SESSION" -c "$PWD" "bash -c $(printf '%q' "$cmd")"
    echo "Lancé dans tmux : tmux attach -t $SESSION"
    echo "Journal         : $log"
    exit 0
fi

# --- outils -----------------------------------------------------------------------
N_STEPS=$(( 3 * ${#PRESETS[@]} ))
STEP=0
T_ALL=$(date +%s)

banner() {   # banner "<modèle>" "<n° dans le modèle>" "<texte>"
    STEP=$(( STEP + 1 ))
    echo
    echo "################################################################################"
    echo "##  [$STEP/$N_STEPS]  $1 · étape $2/3 : $3"
    echo "##  début $(date '+%F %T')   (pipeline lancé depuis $(( ($(date +%s) - T_ALL) / 60 )) min)"
    echo "################################################################################"
}

run_logged() {   # run_logged <journal> <commande...> : exécute, journalise, renvoie le code de sortie
    local log="$1"; shift
    "$@" 2>&1 | tee "$log"
}

done_msg() { echo "  -> terminé $(date '+%F %T') ($(( ($(date +%s) - $1) / 60 )) min)"; }

mkdir -p lenses logs/paper "$RESULTS"
STAMP="$(date +%Y%m%d_%H%M%S)"
echo "=== Pipeline papier : ${PRESETS[*]}  $( [ "$PILOT" = "1" ] && echo '(PILOTE)' ) ==="
echo "    tuned lens $TOKENS tokens · Jacobian lens $JAC_SIZE séquences · calibration LexFrame $CALIB_DOCS documents"
echo "    sorties : lenses/<modèle>${TAG}-all.pt, lenses/<modèle>${TAG}-jacobian.pt, $RESULTS/<modèle>/"

for p in "${PRESETS[@]}"; do
    model="$(model_of "$p")"
    tuned="lenses/${model}${TAG}-all.pt"
    jac="lenses/${model}${TAG}-jacobian.pt"
    out="$RESULTS/$model"

    # --- 1. tuned lens -----------------------------------------------------------
    banner "$model" 1 "tuned lens toutes couches ($TOKENS tokens) -> $tuned"
    if [ -f "$tuned" ]; then
        echo "  déjà présent : étape sautée (supprimer le fichier pour la refaire)"
    else
        t=$(date +%s); log="logs/paper/${STAMP}_${model}${TAG}_1_tuned.log"
        args=(train_lens.py --models "$model" --min-layer 0 --suffix="${TAG}-all" --tokens "$TOKENS")
        if ! run_logged "$log" $PYTHON "${args[@]}"; then
            if grep -q "OutOfMemoryError\|out of memory" "$log"; then
                echo "  manque de mémoire GPU : nouvel essai avec --groups 2"
                run_logged "$log.groups2" $PYTHON "${args[@]}" --groups 2 \
                    || { echo "!! tuned lens $model en échec (journal : $log.groups2)" >&2; exit 1; }
            else
                echo "!! tuned lens $model en échec (journal : $log)" >&2; exit 1
            fi
        fi
        [ -f "$tuned" ] || { echo "!! $tuned absent après l'entraînement" >&2; exit 1; }
        done_msg "$t"
    fi

    # --- 2. Jacobian lens --------------------------------------------------------
    banner "$model" 2 "Jacobian lens ($JAC_SIZE séquences) -> $jac"
    if [ -f "$jac" ]; then
        echo "  déjà présent : étape sautée"
    else
        t=$(date +%s); log="logs/paper/${STAMP}_${model}${TAG}_2_jacobian.log"
        run_logged "$log" $PYTHON fit_jacobian_lens.py --model "$model" --size "$JAC_SIZE" --out "$jac" \
            || { echo "!! Jacobian lens $model en échec (journal : $log)" >&2; exit 1; }
        done_msg "$t"
    fi

    # --- 3. calibration LexFrame + comparaison -----------------------------------
    banner "$model" 3 "calibration LexFrame + comparaison des 4 lens -> $out/"
    if [ -f "$out/DONE" ]; then
        echo "  déjà faite : étape sautée (supprimer $out/DONE pour la refaire)"
    else
        t=$(date +%s); log="logs/paper/${STAMP}_${model}${TAG}_3_compare.log"
        run_logged "$log" $PYTHON compare_readings.py --model "$model" --lens "$tuned" --jacobian "$jac" \
            --calib-docs "$CALIB_DOCS" --out "$out" ${COMPARE_ARGS[@]+"${COMPARE_ARGS[@]}"} \
            || { echo "!! comparaison $model en échec (journal : $log ; contrôles : $out/results.json)" >&2; exit 1; }
        date '+%F %T' > "$out/DONE"
        done_msg "$t"
    fi
done

echo
echo "=== Pipeline terminé $(date '+%F %T') ($(( ($(date +%s) - T_ALL) / 60 )) min au total) ==="
for p in "${PRESETS[@]}"; do
    m="$(model_of "$p")"
    echo "  $m : $RESULTS/$m/  (compare_*.png, agreement_*.png, tradeoff_*.png, results.json, qualitative.md)"
done
if [ "$PILOT" = "1" ]; then
    echo
    echo "Pilote OK. Estimation des lectures en production : \"pilot_estimate_min\" dans $RESULTS/<modèle>/results.json"
    echo "Nettoyage avant la production : rm -r lenses/*-pilot-*.pt $RESULTS"
fi
