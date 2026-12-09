#!/usr/bin/env bash
# Private weekly run for the admin call-policy shadow.
#
# The publish token never lives in the repo. Put it in a 0600 file outside the
# working tree (default: ~/.config/hockeypicks/shadow.env):
#
#   mkdir -p ~/.config/hockeypicks && chmod 700 ~/.config/hockeypicks
#   printf 'HP_ADMIN_PUBLISH_TOKEN=%s\n' '...' > ~/.config/hockeypicks/shadow.env
#   chmod 600 ~/.config/hockeypicks/shadow.env
#
# Scheduled by the launchd plist in this directory (weekly, Sunday 18:00).
# Do NOT run this from a public GitHub Actions workflow: the repo is public and
# the replay contains odds-derived performance.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${HP_SHADOW_ENV:-$HOME/.config/hockeypicks/shadow.env}"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  . "$ENV_FILE"
  set +a
fi

if [[ -z "${HP_ADMIN_PUBLISH_TOKEN:-}" ]]; then
  echo "Missing HP_ADMIN_PUBLISH_TOKEN (expected in $ENV_FILE)." >&2
  exit 1
fi

cd "$REPO"
mkdir -p data/backtest
python3 scripts/call_policy_shadow.py \
  --source bundle \
  --quiet \
  --out data/backtest/call_policy_shadow.json

printf '%s policy shadow updated\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  >> data/backtest/policy_shadow.log
