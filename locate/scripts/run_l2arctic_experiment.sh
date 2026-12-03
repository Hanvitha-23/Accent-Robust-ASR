#!/bin/bash
# L2-ARCTIC Locate experiment runner (Mean Shift)
# Usage: ./run_l2arctic_experiment.sh [accent]
# Examples: ./run_l2arctic_experiment.sh arabic
#           ./run_l2arctic_experiment.sh chinese
#           ./run_l2arctic_experiment.sh all  (run all 6 accents sequentially)

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

ALL_ACCENTS="arabic chinese hindi korean spanish vietnamese"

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

ACCENT="${1:-arabic}"

run_single_accent() {
    local accent=$1
    local config="config/locate_config_l2arctic_${accent}.yaml"
    
    if [ ! -f "$config" ]; then
        echo -e "${RED}Error: config file not found: ${config}${NC}"
        echo -e "${YELLOW}Available accents: ${ALL_ACCENTS}${NC}"
        return 1
    fi
    
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}L2-ARCTIC: American English vs ${accent}${NC}"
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
        echo -e "${YELLOW}Cleaning accent cache...${NC}"
        rm -rf "$PROJECT_ROOT/.cache/activation_cache_l2arctic_accent"
        rm -rf "$PROJECT_ROOT/.cache/audio_features_l2arctic_accent"
        echo -e "${YELLOW}Accent cache cleaned${NC}"
    fi
}

if [ "$ACCENT" = "all" ]; then
    echo -e "${GREEN}Running all 6 L2-ARCTIC accent experiments${NC}"
    for acc in $ALL_ACCENTS; do
        run_single_accent "$acc"
    done
    echo -e "${GREEN}All L2-ARCTIC experiments done${NC}"
else
    run_single_accent "$ACCENT"
fi
