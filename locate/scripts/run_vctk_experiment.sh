#!/bin/bash
# VCTK Locate experiment runner (Mean Shift)
# Usage: ./run_vctk_experiment.sh [accent]
# Examples: ./run_vctk_experiment.sh scottish
#           ./run_vctk_experiment.sh southafrican
#           ./run_vctk_experiment.sh all  (run all accents sequentially)

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

ALL_ACCENTS="scottish southafrican american canadian irish northernirish"

# Check conda env
if [ "$CONDA_DEFAULT_ENV" != "research" ]; then
    echo -e "${RED}Error: please activate research env first: conda activate research${NC}"
    exit 1
fi

# cd to locate directory
cd "$(dirname "$0")/.."

# HuggingFace cache -> project directory
PROJECT_ROOT="$(cd .. && pwd)"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$PROJECT_ROOT/.cache/huggingface"
export HF_HUB_CACHE="$PROJECT_ROOT/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_ROOT/.cache/huggingface"

ACCENT="${1:-scottish}"

run_single_accent() {
    local accent=$1
    local config="config/locate_config_vctk_${accent}.yaml"

    if [ ! -f "$config" ]; then
        echo -e "${RED}Error: config file not found: ${config}${NC}"
        echo -e "${YELLOW}Available accents: ${ALL_ACCENTS}${NC}"
        return 1
    fi

    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}VCTK: English vs ${accent}${NC}"
    echo -e "${GREEN}Config: ${config}${NC}"
    echo -e "${GREEN}========================================${NC}"

    START_TIME=$(date +%s)
    python locate_experiment.py --config "$config"
    EXIT_CODE=$?
    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))
    MINUTES=$((ELAPSED / 60))
    SECONDS=$((ELAPSED % 60))

    if [ $EXIT_CODE -eq 0 ]; then
        echo -e "${GREEN}${accent} done (${MINUTES}m${SECONDS}s)${NC}"
    else
        echo -e "${RED}${accent} failed (exit code: ${EXIT_CODE})${NC}"
        echo -e "${YELLOW}Cleaning cache...${NC}"
        rm -rf "$PROJECT_ROOT/.cache/activation_cache_vctk"
        rm -rf "$PROJECT_ROOT/.cache/audio_features_vctk"
        echo -e "${YELLOW}Cache cleaned${NC}"
    fi
}

if [ "$ACCENT" = "all" ]; then
    echo -e "${GREEN}Running all VCTK accent experiments${NC}"
    for acc in $ALL_ACCENTS; do
        run_single_accent "$acc"
    done
    echo -e "${GREEN}All VCTK experiments done${NC}"
else
    run_single_accent "$ACCENT"
fi
