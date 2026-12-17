#!/usr/bin/env bash
# Install the launchd-runnable copy of the weekly policy shadow.
#
# Why a copy outside the repo: the repo lives under ~/Downloads, which macOS
# TCC blocks for launchd-spawned processes (they do not inherit the terminal's
# Downloads access, so /bin/bash fails with "Operation not permitted", exit
# 126). The runner is therefore self-contained under
# ~/.local/share/hockeypicks-policy-shadow/ and fetches the bundle over HTTPS
# using the token from ~/.config/hockeypicks/shadow.env. No repo files are read
# at run time.
#
# Re-run this script after editing scripts/call_policy_shadow.py,
# src/call_policy.py, src/admin_payload.py or the plist.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${HP_SHADOW_RUNNER_DIR:-$HOME/.local/share/hockeypicks-policy-shadow}"
PLIST_SRC="$REPO/scripts/com.hockeypicks.policy-shadow.plist"
PLIST_DST="$HOME/Library/LaunchAgents/com.hockeypicks.policy-shadow.plist"

mkdir -p "$DEST/scripts" "$DEST/src" "$DEST/data"
cp "$REPO/scripts/call_policy_shadow.py" "$DEST/scripts/"
cp "$REPO/src/call_policy.py" "$DEST/src/"
cp "$REPO/src/admin_payload.py" "$DEST/src/"
cp "$REPO/src/ledger_store.py" "$DEST/src/"
: > "$DEST/src/__init__.py"

cat > "$DEST/run.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
cd "$DEST"
python3 scripts/call_policy_shadow.py \
  --source bundle \
  --quiet \
  --out data/call_policy_shadow.json
printf '%s policy shadow updated\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> data/policy_shadow.log
EOF
chmod 700 "$DEST/run.sh"

cp "$PLIST_SRC" "$PLIST_DST"
launchctl bootout "gui/$(id -u)/com.hockeypicks.policy-shadow" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_DST"
echo "Installed runner in $DEST and loaded $PLIST_DST"
