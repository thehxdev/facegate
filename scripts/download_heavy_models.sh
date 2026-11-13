#!/usr/bin/env bash
# ==============================================================================
# FaceGate - Heavier Face Detection & Recognition Models Downloader
# ==============================================================================
# This script downloads and installs:
#  1. SCRFD-34G Face Detector (34.1 GFLOPs, 9.8M params, 85.3% WIDER Face Hard AP)
#     Source: HuggingFace (immich-app/scrfd_34g_gnkps)
#     Pack: buffalo_34g (~39.4 MB download)
#
#  2. Antelopev2 Model Pack (ResNet-100 ArcFace Recognizer @ Glint360K, 512-d)
#     Source: InsightFace Model Zoo
#     Pack: antelopev2 (~344 MB download)
#
#  3. Hybrid Flagship Pack: antelopev2_34g (SCRFD-34G Detector + ResNet-100 Recognizer)
# ==============================================================================

set -euo pipefail

# ANSI color escape codes
BOLD="\033[1m"
GREEN="\033[0;32m"
CYAN="\033[0;36m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
RESET="\033[0m"

# Default paths
MODELS_DIR="${HOME}/.insightface/models"
TMP_DIR="$(mktemp -d -t facegate_models_XXXXXX)"

cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT INT TERM

# URLs
URL_SCRFD_34G="https://huggingface.co/immich-app/scrfd_34g_gnkps/resolve/main/detection/model.onnx"
URL_ANTELOPEV2="https://github.com/deepinsight/insightface/releases/download/model-zoo/antelopev2.zip"
URL_BUFFALO_L="https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip"

print_header() {
    echo -e "${BOLD}${CYAN}==================================================================${RESET}"
    echo -e "${BOLD}${CYAN}       FaceGate - Heavy Face Detection & Recognition Models       ${RESET}"
    echo -e "${BOLD}${CYAN}==================================================================${RESET}"
}

print_usage() {
    echo -e "${BOLD}Usage:${RESET} $0 [options]"
    echo ""
    echo -e "${BOLD}Options:${RESET}"
    echo "  --all              Download and configure all heavy models (default)"
    echo "  --detector         Download SCRFD-34G detection model only (buffalo_34g)"
    echo "  --recognizer       Download Antelopev2 ResNet-100 recognition pack only"
    echo "  --dir <path>       Target InsightFace model directory (default: ~/.insightface/models)"
    echo "  --skip-verify      Skip post-installation Python verification"
    echo "  -h, --help         Display this help message"
    echo ""
}

# Download helper with interactive progress bar
download_file() {
    local url="$1"
    local dest="$2"
    local label="$3"

    echo -e "${BOLD}${CYAN}[+] Downloading ${label}...${RESET}"
    echo -e "    Source: ${url}"
    echo -e "    Destination: ${dest}"

    if command -v curl &> /dev/null; then
        # curl -# displays animated progress bar; -f fails on HTTP errors; -L follows redirects
        curl -fL --retry 3 --retry-delay 2 --progress-bar "${url}" -o "${dest}"
    elif command -v wget &> /dev/null; then
        wget --show-progress -q -c "${url}" -O "${dest}"
    else
        echo -e "${RED}[ERROR] Neither 'curl' nor 'wget' was found on your system.${RESET}" >&2
        exit 1
    fi

    if [[ ! -s "${dest}" ]]; then
        echo -e "${RED}[ERROR] Download failed: ${dest} is empty or missing.${RESET}" >&2
        exit 1
    fi
    echo -e "${GREEN}[✓] Download complete: $(du -h "${dest}" | cut -f1)${RESET}\n"
}

ensure_buffalo_l_base() {
    local buffalo_dir="${MODELS_DIR}/buffalo_l"
    if [[ ! -d "${buffalo_dir}" || ! -f "${buffalo_dir}/w600k_r50.onnx" ]]; then
        echo -e "${YELLOW}[!] buffalo_l base pack not found in ${buffalo_dir}.${RESET}"
        echo -e "${CYAN}[+] Downloading base buffalo_l pack (~288 MB)...${RESET}"
        local zip_dest="${TMP_DIR}/buffalo_l.zip"
        download_file "${URL_BUFFALO_L}" "${zip_dest}" "buffalo_l base pack"
        mkdir -p "${buffalo_dir}"
        unzip -q -o "${zip_dest}" -d "${buffalo_dir}"
        rm -f "${zip_dest}"
    fi
}

install_scrfd_34g() {
    echo -e "${BOLD}${YELLOW}------------------------------------------------------------------${RESET}"
    echo -e "${BOLD}${YELLOW} Installing SCRFD-34G Face Detection Model (34.1 GFLOPs)           ${RESET}"
    echo -e "${BOLD}${YELLOW}------------------------------------------------------------------${RESET}"

    ensure_buffalo_l_base

    local scrfd_file="${TMP_DIR}/scrfd_34g_gnkps.onnx"
    download_file "${URL_SCRFD_34G}" "${scrfd_file}" "SCRFD-34G KPS ONNX model (~39.4 MB)"

    local target_pack="${MODELS_DIR}/buffalo_34g"
    mkdir -p "${target_pack}"

    echo -e "${CYAN}[+] Setting up 'buffalo_34g' model pack in ${target_pack}...${RESET}"
    # Copy shared auxiliary models from buffalo_l
    cp -u "${MODELS_DIR}/buffalo_l/w600k_r50.onnx" "${target_pack}/"
    cp -u "${MODELS_DIR}/buffalo_l/2d106det.onnx" "${target_pack}/"
    cp -u "${MODELS_DIR}/buffalo_l/1k3d68.onnx" "${target_pack}/"
    cp -u "${MODELS_DIR}/buffalo_l/genderage.onnx" "${target_pack}/"

    # Install SCRFD-34G as the single detector in this pack
    cp "${scrfd_file}" "${target_pack}/det_34g.onnx"
    # Ensure standard 10g is not present in buffalo_34g
    rm -f "${target_pack}/det_10g.onnx"

    # Also keep a shared copy in ~/.insightface/models/
    cp "${scrfd_file}" "${MODELS_DIR}/scrfd_34g_kps.onnx"

    echo -e "${GREEN}[✓] buffalo_34g model pack successfully configured.${RESET}\n"
}

install_antelopev2() {
    echo -e "${BOLD}${YELLOW}------------------------------------------------------------------${RESET}"
    echo -e "${BOLD}${YELLOW} Installing Antelopev2 Model Pack (ResNet-100 ArcFace, ~344 MB)     ${RESET}"
    echo -e "${BOLD}${YELLOW}------------------------------------------------------------------${RESET}"

    local zip_dest="${TMP_DIR}/antelopev2.zip"
    download_file "${URL_ANTELOPEV2}" "${zip_dest}" "antelopev2.zip (~344 MB)"

    local target_pack="${MODELS_DIR}/antelopev2"
    mkdir -p "${target_pack}"

    echo -e "${CYAN}[+] Extracting antelopev2 pack to ${target_pack}...${RESET}"
    unzip -q -o "${zip_dest}" -d "${target_pack}"
    rm -f "${zip_dest}"

    echo -e "${GREEN}[✓] antelopev2 model pack successfully configured.${RESET}\n"
}

setup_antelopev2_34g_hybrid() {
    local antelope_dir="${MODELS_DIR}/antelopev2"
    local scrfd_file="${MODELS_DIR}/scrfd_34g_kps.onnx"
    local hybrid_dir="${MODELS_DIR}/antelopev2_34g"

    if [[ -d "${antelope_dir}" && -f "${scrfd_file}" ]]; then
        echo -e "${BOLD}${YELLOW}------------------------------------------------------------------${RESET}"
        echo -e "${BOLD}${YELLOW} Setting Up Hybrid Flagship Pack: antelopev2_34g                  ${RESET}"
        echo -e "${BOLD}${YELLOW} (SCRFD-34G Detector + ResNet-100 Glint360K Recognizer)          ${RESET}"
        echo -e "${BOLD}${YELLOW}------------------------------------------------------------------${RESET}"

        mkdir -p "${hybrid_dir}"
        cp -u "${antelope_dir}/glintr100.onnx" "${hybrid_dir}/"
        cp -u "${antelope_dir}/2d106det.onnx" "${hybrid_dir}/"
        cp -u "${antelope_dir}/1k3d68.onnx" "${hybrid_dir}/"
        cp -u "${antelope_dir}/genderage.onnx" "${hybrid_dir}/"
        cp "${scrfd_file}" "${hybrid_dir}/det_34g.onnx"
        rm -f "${hybrid_dir}/scrfd_10g_bnkps.onnx"

        echo -e "${GREEN}[✓] antelopev2_34g hybrid flagship pack successfully configured.${RESET}\n"
    fi
}

verify_models() {
    echo -e "${BOLD}${CYAN}==================================================================${RESET}"
    echo -e "${BOLD}${CYAN}               Verifying Installed Model Packs                    ${RESET}"
    echo -e "${BOLD}${CYAN}==================================================================${RESET}"

    local py_cmd="python3"
    if command -v uv &> /dev/null; then
        py_cmd="uv run python"
    fi

    ${py_cmd} -c '
import sys
from pathlib import Path
import onnxruntime
from insightface.app import FaceAnalysis

packs_to_check = ["buffalo_l", "buffalo_34g", "antelopev2", "antelopev2_34g"]
root_dir = Path.home() / ".insightface" / "models"

print(f"{packs_to_check=}")
for pack in packs_to_check:
    pack_dir = root_dir / pack
    if not pack_dir.exists():
        continue
    try:
        app = FaceAnalysis(name=pack, allowed_modules=["detection", "recognition"], providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(640, 640))
        det = app.models.get("detection")
        rec = app.models.get("recognition")
        det_name = type(det).__name__ if det else "None"
        rec_name = type(rec).__name__ if rec else "None"
        print(f"  [✓] Model pack \"{pack}\" verified: Detector={det_name}, Recognizer={rec_name}")
    except Exception as e:
        print(f"  [✗] Failed to load \"{pack}\": {e}", file=sys.stderr)
'
}

# --- Argument Parsing ---
DO_DETECTOR=false
DO_RECOGNIZER=false
SKIP_VERIFY=false

if [[ $# -eq 0 ]]; then
    DO_DETECTOR=true
    DO_RECOGNIZER=true
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all)
            DO_DETECTOR=true
            DO_RECOGNIZER=true
            shift
            ;;
        --detector|--scrfd-34g)
            DO_DETECTOR=true
            shift
            ;;
        --recognizer|--antelopev2)
            DO_RECOGNIZER=true
            shift
            ;;
        --dir)
            MODELS_DIR="$2"
            shift 2
            ;;
        --skip-verify)
            SKIP_VERIFY=true
            shift
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            echo -e "${RED}[ERROR] Unknown option: $1${RESET}" >&2
            print_usage
            exit 1
            ;;
    esac
done

mkdir -p "${MODELS_DIR}"
print_header
echo -e "Destination base directory: ${BOLD}${MODELS_DIR}${RESET}\n"

if [[ "${DO_DETECTOR}" == "true" ]]; then
    install_scrfd_34g
fi

if [[ "${DO_RECOGNIZER}" == "true" ]]; then
    install_antelopev2
fi

if [[ -d "${MODELS_DIR}/antelopev2" && -f "${MODELS_DIR}/scrfd_34g_kps.onnx" ]]; then
    setup_antelopev2_34g_hybrid
fi

if [[ "${SKIP_VERIFY}" == "false" ]]; then
    verify_models
fi

echo -e "${BOLD}${GREEN}==================================================================${RESET}"
echo -e "${BOLD}${GREEN}               Installation Completed Successfully                ${RESET}"
echo -e "${BOLD}${GREEN}==================================================================${RESET}"
echo -e "You can now use the new models with FaceGate via '--model-name' / '-m':"
echo ""
echo -e "  ${BOLD}1. Flagship Detection (SCRFD-34G):${RESET}"
echo -e "     uv run facegate register --name \"<NAME>\" --model-name buffalo_34g"
echo -e "     uv run facegate recognize --model-name buffalo_34g"
echo ""
echo -e "  ${BOLD}2. Flagship Biometrics (ResNet-100 ArcFace):${RESET}"
echo -e "     uv run facegate register --name \"<NAME>\" --model-name antelopev2"
echo -e "     uv run facegate recognize --model-name antelopev2"
echo ""
echo -e "  ${BOLD}3. Ultimate Hybrid (SCRFD-34G Detector + ResNet-100 Recognizer):${RESET}"
echo -e "     uv run facegate register --name \"<NAME>\" --model-name antelopev2_34g"
echo -e "     uv run facegate recognize --model-name antelopev2_34g"
echo ""
