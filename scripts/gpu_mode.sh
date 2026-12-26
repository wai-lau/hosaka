#!/usr/bin/env bash
# gpu_mode.sh -- arbitrate the home-box GPUs between Charlie (hosaka's quality
# voice) and ollama. Single source of truth for the systemctl logic; ~/bin/homo,
# ~/bin/emo and the gpu-mode service all call this. Idempotent.
#
# hosaka-server runs in EVERY mode with nicole (Kokoro, GTX 1660) + GLaDOS
# (Piper, CPU), so the reader voice is always on. The mode only decides who gets
# the 5070 Ti:
#
#   homo  -> Charlie loaded (Chatterbox + RVC), ollama off
#   lomo  -> Charlie not loaded, ollama left as it is (the box is busy with
#            other work; nicole + GLaDOS only)
#   emo   -> ollama on, Charlie not loaded
#   idle  -> ollama off, Charlie not loaded
#   status-> print one of: homo | lomo | emo | idle | mixed
#
# The last verb asked for is kept in $XDG_STATE_HOME/hosaka/gpu-mode so status
# can tell lomo from emo/idle (all three serve nicole without Charlie): status
# says lomo while hosaka-server is up, Charlie is off and lomo was the last ask.
#
# A switch writes $XDG_STATE_HOME/hosaka/charlie (what the server loads at its next
# start, hosaka/charlie_state.py), then asks the running server to load or drop
# Charlie in place (POST /charlie/on|off, hosaka/server/charlie_switch.py), so nicole
# never stops. It restarts the server instead when it cannot ask: the server is down,
# no gpu-mode token is found, the call fails, or the server started nicole-only for
# Qwen (only a restart brings GLaDOS back then). The 5070 Ti holds one of Charlie
# or a Qwen model (scripts/qwen_lock.sh): homo first unloads Qwen's model (its
# server stays up, idle) and is refused if the model will not unload. While a
# Qwen model is loaded the server starts nicole-only (start_server.sh forces
# Charlie and GLaDOS off then; nicole fits on the GTX 1660 beside Qwen).
set -euo pipefail
here=$(dirname "$0")
# shellcheck source=qwen_lock.sh
. "$here/qwen_lock.sh"

state=${XDG_STATE_HOME:-$HOME/.local/state}/hosaka/charlie
asked=${XDG_STATE_HOME:-$HOME/.local/state}/hosaka/gpu-mode
url=${HOSAKA_URL:-http://127.0.0.1:8123}

ollama_active()  { [ "$(systemctl is-active ollama 2>/dev/null)" = active ]; }
hosaka_active()  { [ "$(systemctl --user is-active hosaka-server 2>/dev/null)" = active ]; }
charlie_flag()   { [ "$(cat "$state" 2>/dev/null)" = on ]; }

# The server's bearer token: gpu-mode.service has it in its env; a shell (~/bin/homo)
# reads the file hosaka/auth.py reads.
token() {
  if [ -n "${GPU_MODE_TOKEN:-}" ]; then printf %s "$GPU_MODE_TOKEN"; return; fi
  sed -n 's/^GPU_MODE_TOKEN=//p' "$HOME/.config/hosaka/gpu-mode.env" 2>/dev/null | head -n1
}
# server <max-seconds> <curl args...>: call the running server. The token goes on
# stdin, never argv, where any process listing would show it. Fails with no token.
server() {
  local m=$1 tok
  shift
  tok=$(token)
  [ -n "$tok" ] || return 1
  printf 'Authorization: Bearer %s\n' "$tok" | curl -fsS -m "$m" -H @- "$@" 2>/dev/null
}
# The running server's value of env var $1 (empty when unset or no server).
server_env() {
  local pid
  pid=$(systemctl --user show -p MainPID --value hosaka-server 2>/dev/null)
  tr '\0' '\n' 2>/dev/null < "/proc/${pid:-0}/environ" | sed -n "s/^$1=//p"
}
# Ask the running server first: Charlie loads and drops in place, so the flag and the
# server's start env can both be stale. Without an answer: the server's env, then the
# flag (start_server.sh forces HOSAKA_CHARLIE=0 while a Qwen model is loaded and leaves
# the flag on).
charlie_loaded() {
  hosaka_active || return 1
  local live
  if live=$(server 3 "$url/charlie"); then
    [[ $live == *'"charlie":"on"'* ]]
    return
  fi
  case $(server_env HOSAKA_CHARLIE) in 0) return 1 ;; 1) return 0 ;; esac
  charlie_flag
}
# switch_in_place on|off: load or drop Charlie in the running server. Fails (the
# caller then restarts the server) when the server is down, cannot be asked, or
# started nicole-only for Qwen. Loading takes 31 to 80 s; dropping waits for a Charlie
# stream already playing, hence the long cap.
switch_in_place() {
  hosaka_active || return 1
  [ "$(server_env HOSAKA_GLADOS)" = 0 ] && return 1
  server 300 -X POST "$url/charlie/$1" >/dev/null
}

set_charlie() { mkdir -p "$(dirname "$state")"; echo "$1" > "$state"; }
set_asked()   { mkdir -p "$(dirname "$asked")"; echo "$1" > "$asked"; }
asked_lomo()  { [ "$(cat "$asked" 2>/dev/null)" = lomo ]; }

status() {
  local o=0 c=0
  ollama_active && o=1
  charlie_loaded && c=1
  if   [ "$c" = 1 ] && [ "$o" = 0 ]; then echo homo
  elif [ "$c" = 1 ]; then echo mixed   # invariant violation: Charlie and ollama both up
  elif hosaka_active && asked_lomo; then echo lomo
  elif [ "$o" = 1 ]; then echo emo
  else echo idle
  fi
}

# Drop Charlie (if loaded) and make sure nicole is serving. Dropping in place frees
# the 5070 Ti with no blip, a restart where that is not possible; an already
# nicole-only server is left alone.
nicole_only() {
  local was_loaded=0
  charlie_loaded && was_loaded=1
  set_charlie off
  if [ "$was_loaded" = 1 ]; then
    switch_in_place off || systemctl --user restart hosaka-server
  elif ! hosaka_active; then
    systemctl --user restart hosaka-server
  fi
}

case "${1:-status}" in
  homo)
    [ "$(status)" = homo ] && { echo "already homo"; exit 0; }
    unload_qwen_models || exit 1
    sudo systemctl stop ollama
    set_asked homo
    set_charlie on
    switch_in_place on || systemctl --user restart hosaka-server
    echo "-> homo (ollama off, Charlie + nicole up)"
    ;;
  lomo)
    [ "$(status)" = lomo ] && { echo "already lomo"; exit 0; }
    set_asked lomo
    nicole_only
    echo "-> lomo (nicole up, Charlie off, ollama untouched)"
    ;;
  emo)
    [ "$(status)" = emo ] && { echo "already emo"; exit 0; }
    set_asked emo
    nicole_only
    sudo systemctl start ollama
    echo "-> emo (ollama up, nicole up, Charlie off)"
    ;;
  idle)
    [ "$(status)" = idle ] && hosaka_active && { echo "already idle"; exit 0; }
    set_asked idle
    nicole_only
    sudo systemctl stop ollama
    echo "-> idle (ollama off, nicole up, Charlie off)"
    ;;
  status) status ;;
  *) echo "usage: gpu_mode.sh {homo|lomo|emo|idle|status}" >&2; exit 2 ;;
esac
