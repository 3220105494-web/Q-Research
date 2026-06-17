#!/bin/bash
# Q-Research Demo Script
# Usage: bash scripts/demo.sh [healthy|leakage|regime-shift]

SCENARIO="${1:-healthy}"

echo "Q-Research Demo: $SCENARIO"
echo "==========================="

python -m uv run qresearch demo init
python -m uv run qresearch demo run --scenario "$SCENARIO"

echo ""
echo "Demo complete. Scenario: $SCENARIO"
