#!/usr/bin/env bash
set -euo pipefail

DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <real|DDS-network-interface> <converted-motion-directory> [--policy-file model.onnx] [deployment options...]" >&2
    exit 2
fi

INTERFACE="$1"
MOTION_DIR="$2"
shift 2
if [[ "${INTERFACE}" == "real" ]]; then
    mapfile -t candidates < <(ip -o -4 addr show | awk '$4 ~ /^192\.168\.123\./ {print $2}' | sort -u)
    if [[ ${#candidates[@]} -ne 1 ]]; then
        echo "Expected one G1 network interface with a 192.168.123.x address; found ${#candidates[@]}. Pass the interface name explicitly." >&2
        exit 1
    fi
    INTERFACE="${candidates[0]}"
fi
POLICY_ONNX="${PERCEPTIVE_SONIC_ONNX:-${DEPLOY_ROOT}/policy/depth_student.onnx}"
DEPLOY_OPTIONS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --policy-file)
            if [[ $# -lt 2 || -z "$2" ]]; then
                echo "--policy-file requires an ONNX path" >&2
                exit 2
            fi
            POLICY_ONNX="$2"
            shift 2
            ;;
        *)
            DEPLOY_OPTIONS+=("$1")
            shift
            ;;
    esac
done
if [[ ! -f "${POLICY_ONNX}" || ! -f "${POLICY_ONNX}.data" ]]; then
    echo "Missing ONNX model or external data file: ${POLICY_ONNX}" >&2
    echo "Place the exported ONNX and its .onnx.data companion in ${DEPLOY_ROOT}/policy/, or pass --policy-file /path/to/model.onnx." >&2
    exit 1
fi
if [[ ! -d "${MOTION_DIR}" ]]; then
    echo "Motion directory not found: ${MOTION_DIR}" >&2
    exit 1
fi
exec "${DEPLOY_ROOT}/build/perceptive_sonic_deploy" \
    "${INTERFACE}" "${POLICY_ONNX}" "${MOTION_DIR}" \
    --perceptive-policy --depth-camera \
    --obs-config "${DEPLOY_ROOT}/config/observation.yaml" "${DEPLOY_OPTIONS[@]}"
