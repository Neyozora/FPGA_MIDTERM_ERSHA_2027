#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v vivado >/dev/null 2>&1; then
    for s in /tools/Xilinx/Vivado/*/settings64.sh /opt/Xilinx/Vivado/*/settings64.sh "$HOME"/Xilinx/Vivado/*/settings64.sh; do
        if [ -f "$s" ]; then
            echo "Sourcing Vivado environment: $s"
            # shellcheck disable=SC1090
            source "$s"
            break
        fi
    done
fi

if ! command -v vivado >/dev/null 2>&1; then
    echo "ERROR: 'vivado' not found in PATH. Please run: source /tools/Xilinx/Vivado/<version>/settings64.sh"
    exit 1
fi

echo "Building Project 1 (Fashion-MNIST 2-Layer CNN) for Spartan-7 ZERO7 (xc7s25csga225-1)..."
vivado -mode batch -source "${SCRIPT_DIR}/build_vivado_m1.tcl"
echo "Done! Check ${SCRIPT_DIR}/output_bitstream/zero7_top_m1.bit"
