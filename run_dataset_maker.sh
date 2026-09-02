#!/usr/bin/env bash

set -euo pipefail

# Directory paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARTICLES_DIR="/home/diptaparna/.cache/colliderml/CERN__ColliderML-Release-1/ttbar_pu200_particles/data/ttbar_pu200_particles"
TRACKS_DIR="/home/diptaparna/.cache/colliderml/CERN__ColliderML-Release-1/ttbar_pu200_tracks/data/ttbar_pu200_tracks"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/hdf5_datasets}"

# Python executable (use virtual environment if available, else python3)
if [ -f "${SCRIPT_DIR}/.venv/bin/python" ]; then
    PYTHON_EXEC="${SCRIPT_DIR}/.venv/bin/python"
elif command -v uv &>/dev/null; then
    PYTHON_EXEC="uv run python"
else
    PYTHON_EXEC="python3"
fi

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo "=========================================================="
echo "Starting dataset creation for 100 particle-track pairs"
echo "Particles dir: ${PARTICLES_DIR}"
echo "Tracks dir:    ${TRACKS_DIR}"
echo "Output dir:    ${OUTPUT_DIR}"
echo "Python exec:   ${PYTHON_EXEC}"
echo "=========================================================="

START_IDX=0
END_IDX=99
TOTAL_FILES=$((END_IDX - START_IDX + 1))

for ((i = START_IDX; i <= END_IDX; i++)); do
    FILE_NAME=$(printf "train-%05d-of-01000.parquet" "$i")
    PARTICLES_FILE="${PARTICLES_DIR}/${FILE_NAME}"
    TRACKS_FILE="${TRACKS_DIR}/${FILE_NAME}"
    OUTPUT_FILE="${OUTPUT_DIR}/dataset_${i}.h5"

    CURRENT_NUM=$((i - START_IDX + 1))
    echo "[${CURRENT_NUM}/${TOTAL_FILES}] Processing ${FILE_NAME} -> $(basename "${OUTPUT_FILE}")..."

    if [ ! -f "${PARTICLES_FILE}" ]; then
        echo "Error: Particles file not found: ${PARTICLES_FILE}" >&2
        exit 1
    fi

    if [ ! -f "${TRACKS_FILE}" ]; then
        echo "Error: Tracks file not found: ${TRACKS_FILE}" >&2
        exit 1
    fi

    ${PYTHON_EXEC} "${SCRIPT_DIR}/dataset_maker.py" \
        --particles "${PARTICLES_FILE}" \
        --tracks "${TRACKS_FILE}" \
        --output "${OUTPUT_FILE}"
done

echo "=========================================================="
echo "Successfully processed all ${TOTAL_FILES} pairs."
echo "HDF5 datasets saved to: ${OUTPUT_DIR}"
echo "=========================================================="
