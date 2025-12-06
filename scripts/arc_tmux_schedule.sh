#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${1:-arc_trm}"
REPO_DIR="${REPO_DIR:-$HOME/arc-trm/TinyRecursiveModels}"

tmux new-session -d -s "${SESSION_NAME}" -c "${REPO_DIR}" \
  "bash -lc './scripts/queue_arc_experiments.sh; echo \"[queue] done at \$(date)\"; read'"

echo "Started tmux session: ${SESSION_NAME}"
echo "Attach with:"
echo "  tmux attach -t ${SESSION_NAME}"
