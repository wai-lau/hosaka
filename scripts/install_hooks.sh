#!/usr/bin/env bash
# Install this repo's git hooks. Run once per clone (hooks are not cloned, so without
# this the checks are silently absent).
#   pre-commit: ruff + the line-length check, through .pre-commit-config.yaml
#   pre-push:   scripts/git-hooks/pre-push (public-leak-check)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
hooks=$(git rev-parse --git-common-dir)/hooks

.venv-dev/bin/pre-commit install

# A symlink, so the hook follows the tracked file. An existing pre-push that is not ours
# is left alone: chain it by hand rather than lose it.
if [ -e "$hooks/pre-push" ] && [ ! -L "$hooks/pre-push" ]; then
  echo "install_hooks: $hooks/pre-push exists and is not our symlink; not replaced" >&2
  exit 1
fi
ln -sfn ../../scripts/git-hooks/pre-push "$hooks/pre-push"
echo "hooks installed: pre-commit (pre-commit framework), pre-push -> scripts/git-hooks/pre-push"
