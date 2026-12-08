#!/usr/bin/env bash
# droplet_host.sh: source this, then call droplet_host to get the droplet's ssh login.
#
# The login is kept out of this public repo. It is HOSAKA_DROPLET when that is set,
# else DROPLET from ~/.secrets. The file is read here, so a systemd unit (which has
# no interactive shell environment) resolves the host the same way a terminal does.
# With neither set the call fails with a message: it never guesses a host.
droplet_host() {
  local host=${HOSAKA_DROPLET:-}
  if [ -z "$host" ] && [ -r "$HOME/.secrets" ]; then
    # In a subshell, so nothing else from ~/.secrets reaches the caller's environment.
    # shellcheck source=/dev/null
    host=$(set +eu; . "$HOME/.secrets" >/dev/null 2>&1; printf '%s' "${DROPLET:-}")
  fi
  if [ -z "$host" ]; then
    echo "droplet host unknown: set HOSAKA_DROPLET, or DROPLET in ~/.secrets" >&2
    return 1
  fi
  printf '%s\n' "$host"
}
