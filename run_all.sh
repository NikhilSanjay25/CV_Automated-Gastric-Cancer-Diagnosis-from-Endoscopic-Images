#!/bin/bash
# End-to-end reproduction: data -> training -> proposed system -> evaluation -> figures/tables -> paper
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
export PYTHONWARNINGS=ignore

# --- Data: only fetch / preprocess what is not already on disk ---------------------------
# raw data present?  (download_data.py name -> path that proves it is there)
raw_ok() {
  case $1 in
    kvasir)       [ -d data/raw/kvasir_v2/kvasir-dataset-v2 ] || [ -f data/raw/zips/kvasir-dataset-v2.zip ] ;;
    gastrovision) [ -d data/raw/gastrovision/dataset ] ;;
    cvc)          [ -d data/raw/cvc_clinicdb/CVC-ClinicDB ] ;;
    kvasirseg)    [ -d data/raw/kvasirseg/segmented-images ] ;;
  esac
}
# preprocessed cache present?
cache_ok() { [ -f "data/cache/$1_x.npy" ] && [ -f "data/cache/$1_meta.json" ]; }

NEED_DL=(); NEED_PREP=()
for D in kvasir gastrovision cvc kvasirseg; do
  cache_ok $D && continue                       # cache exists -> raw data not needed
  NEED_PREP+=($D)
  raw_ok $D || NEED_DL+=($D)
done
if [ ${#NEED_DL[@]} -gt 0 ];   then echo ">>> downloading: ${NEED_DL[*]}";   $PY scripts/download_data.py "${NEED_DL[@]}"; else echo ">>> raw data: nothing to download"; fi
if [ ${#NEED_PREP[@]} -gt 0 ]; then echo ">>> preparing:   ${NEED_PREP[*]}"; $PY src/prepare_data.py "${NEED_PREP[@]}"; else echo ">>> cache: all datasets already prepared"; fi
# final guard: never start training without the data
for D in kvasir gastrovision cvc kvasirseg; do
  cache_ok $D || { echo "ERROR: data/cache/${D}_x.npy missing after prepare step" >&2; exit 1; }
done
for DS in kvasir gastrovision; do
  EP=5; [ "$DS" != kvasir ] && EP=4
  $PY src/classical.py $DS                                      # SIFT-BoVW + SVM
  scripts/train_queue.sh $DS $EP                                 # 8 CNN/ViT baselines + focal stages
  VIEWS=$([ $DS = kvasir ] && echo 3 || echo 1) $PY src/proposed.py $DS                                        # Bi-LSTM, cascade, tau, artifacts
  $PY src/evaluate.py robust $DS                                 # baselines under artifacts
done
$PY src/evaluate.py efficiency                                   # params / GMACs / FPS
$PY src/evaluate.py crossdata                                    # CVC-ClinicDB, Kvasir-SEG
$PY src/gradcam.py                                               # Grad-CAM + localisation
$PY src/make_figures.py
$PY src/make_tables.py
cd paper && tectonic main.tex
