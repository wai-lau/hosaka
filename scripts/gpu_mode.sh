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
#   keep  -> no mode: run every 30 s by the gpu-mode service, it keeps Charlie loaded in
#            homo (see keep() below)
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
port=${HOSAKA_PORT:-8123}
lockf=${XDG_STATE_HOME:-$HOME/.local/state}/hosaka/switch.lock
py=${HOSAKA_PYTHON:-$here/../.venv-dev/bin/python}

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

# One switch at a time, whoever asks (the service, ~/bin/homo, keep): a mode verb waits for
# the one running, keep skips its round. The lock is held until the script exits.
switch_lock() {
  mkdir -p "$(dirname "$lockf")"
  exec 9>> "$lockf"
  flock "$@" 9
}

# room room|crowded: hosaka/gpu_room.py reads the 5070 Ti and prints the reading.
room() { PYTHONPATH="$here/.." "$py" -m hosaka.gpu_room "$1"; }

# No client connected to the server (a remote user's socket, a REPL): a restart would cut
# them. An ss that fails counts as users.
no_users() {
  local out
  out=$(ss -tnH state established "( sport = :$port )" 2>/dev/null) || return 1
  [ -z "$out" ]
}

# The system ollama has run at least HOSAKA_KEEP_HOLD_S with no model loaded and no client
# connected. Its unit is enabled, so it comes up by itself with Linux, even in homo, and
# keep then never brought Charlie back (off from 2026-12-31 19:34 to 2027-01-01 23:44).
# A fresh start gets the hold's time to be used; no answer counts as in use.
ollama_url=${HOSAKA_OLLAMA_URL:-http://127.0.0.1:11434}
ollama_idle_long() {
  local since out
  since=$(systemctl show -p ActiveEnterTimestamp --value ollama 2>/dev/null)
  [ -n "$since" ] && since=$(date -d "$since" +%s 2>/dev/null) || return 1
  [ $(($(date +%s) - since)) -ge "${HOSAKA_KEEP_HOLD_S:-300}" ] || return 1
  out=$(curl -fsS -m 3 "$ollama_url/api/ps" 2>/dev/null) || return 1
  case $out in *'"models":[]'*) ;; *) return 1 ;; esac
  out=$(ss -tnH state established "( sport = :${ollama_url##*:} )" 2>/dev/null) || return 1
  [ -z "$out" ]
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

# True while Charlie was dropped less than HOSAKA_KEEP_HOLD_S ago: the flag went off then
# (Qwen's take, a step aside, a failed load).
held_off() {
  [ -f "$state" ] && ! charlie_flag || return 1
  [ $(($(date +%s) - $(stat -c %Y "$state"))) -lt "${HOSAKA_KEEP_HOLD_S:-300}" ]
}

# keep: Charlie stays loaded in homo (asked for 2026-12-29), the way nicole is. Charlie comes
# back by itself once the 5070 Ti is free again (Qwen's model unloaded, a game closed), and
# steps aside when a game or other program leaves too little room beside it, or a Qwen model
# got loaded beside it (Qwen's newer request wins, as in qwen_lock.sh). That step aside is
# what keeps the card from overfilling: Qwen's loader reads free memory from the WSL driver,
# which does not see Charlie's (15,011 MiB free there against 12,621 by the Windows reading,
# measured by mates 2026-12-29), so Qwen takes its full share beside Charlie. It never pushes: it
# loads only with room to spare (hosaka/gpu_room.py) and not within HOSAKA_KEEP_HOLD_S of a
# drop, so it cannot race the Qwen load that dropped it. It restarts the server only to undo
# a Qwen-time start (no GLaDOS), and only with no client connected. Every line goes to
# stdout: the service logs it.
keep() {
  [ "$(cat "$asked" 2>/dev/null)" = homo ] || return 0
  hosaka_active || return 0 # down: hosaka-health brings it back
  local live why free
  live=$(server 3 "$url/charlie") || return 0 # no answer: still starting, or no token
  case $live in
    *'"loading"'*) return 0 ;;
    *'"on"'*)
      if ! refuse_if_qwen_holds_gpu 2>/dev/null; then
        why="a Qwen model is loaded"
      elif why=$(room crowded); then
        why="$why, too little beside it"
      else
        return 0
      fi
      set_charlie off
      if server 300 -X POST "$url/charlie/off" >/dev/null; then
        echo "keep: Charlie stepped aside ($why)"
      else
        echo "keep: Charlie should step aside ($why), but the drop failed"
      fi
      return 0
      ;;
  esac
  if ollama_active; then
    ollama_idle_long || return 0 # in use or just started: leave it
    sudo systemctl stop ollama
    echo "keep: stopped the system ollama, idle in homo (it starts by itself with Linux)"
  fi
  refuse_if_qwen_holds_gpu 2>/dev/null || return 0
  held_off && return 0
  free=$(room room) || return 0
  # A Qwen request writes the flag off each time (mates qwen-gpu-take): one that came in
  # while the card was read, or between the two lines below, wins.
  held_off && return 0
  set_charlie on
  charlie_flag || return 0
  if [ "$(server_env HOSAKA_GLADOS)" = 0 ]; then
    no_users || return 0 # try again next round
    systemctl --user restart hosaka-server
    echo "keep: restarted hosaka-server with Charlie and GLaDOS ($free)"
  elif switch_in_place on; then
    echo "keep: Charlie is back ($free)"
  else
    set_charlie off # held off: the next try comes after HOSAKA_KEEP_HOLD_S
    echo "keep: Charlie did not load ($free); trying again in ${HOSAKA_KEEP_HOLD_S:-300} s"
  fi
}

case "${1:-status}" in
  homo | lomo | emo | idle)
    switch_lock -w 600 || { echo "another GPU-mode switch is still running" >&2; exit 1; }
    ;;
  keep) switch_lock -n || exit 0 ;;
esac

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
  keep) keep ;;
  *) echo "usage: gpu_mode.sh {homo|lomo|emo|idle|status|keep}" >&2; exit 2 ;;
esac
