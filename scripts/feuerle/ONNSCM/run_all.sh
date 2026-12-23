#!/usr/bin/env bash
# Runs E1 (fair_comparison.py) and E2 (greedy_comparison.py) one after the other with the final settings of the paper
# (25k dofs). Results: <name>.dat, output: <name>.log, start, end and exit codes: run_all.log. Existing results are
# overwritten.
#   ./run_all.sh
# As a service of its own without swap, independent of the terminal:
#   systemd-run --user --unit=onnscm --collect -p WorkingDirectory="$PWD" -p MemorySwapMax=0 ./run_all.sh
# Export for the paper afterwards:
#   python export_paper_data.py <paper>/plots/data

cd "$(dirname "$0")"
export PYTHONPATH="$PWD/../../.." OMP_NUM_THREADS=8
PYTHON=${PYTHON:-python}
log() { echo "$(date '+%F %T') $*" | tee -a run_all.log; }
for name in fair_comparison greedy_comparison; do
    log "$name start"
    "$PYTHON" -u "$name.py" 2>&1 | tee "$name.log"
    log "$name end, exit code ${PIPESTATUS[0]}"
done
