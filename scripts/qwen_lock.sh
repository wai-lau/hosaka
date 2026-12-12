#!/usr/bin/env bash
# Charlie vs Qwen on the 5070 Ti (owner decision, 2026-12-11: one model on the 5070 Ti, the
# most recently used stays, a request for the other switches). The mates `qwen` launcher
# writes ${XDG_STATE_HOME:-~/.local/state}/qwen/locks/<pid>: content `ollama-server` for
# Qwen's private Ollama server, anything else for a session. Qwen keeps its server and
# sessions up all the time, so a lock alone does not hold the card: Qwen holds it only while
# a live `ollama-server` lock's server (its OLLAMA_HOST, from /proc/<pid>/environ) lists a
# model in /api/ps. A lock whose pid is gone is stale: removed.

# Print the OLLAMA_HOST of each live Qwen server, one per line; remove stale locks.
_qwen_servers() {
  local dir=${XDG_STATE_HOME:-$HOME/.local/state}/qwen/locks f pid host
  for f in "$dir"/*; do
    [ -f "$f" ] || continue
    pid=${f##*/}
    case $pid in '' | *[!0-9]*) continue ;; esac
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f -- "$f"
      continue
    fi
    [ "$(cat "$f" 2>/dev/null)" = ollama-server ] || continue
    host=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^OLLAMA_HOST=//p')
    [ -n "$host" ] && echo "${host#http://}"
  done
  return 0
}

# Print the names of the models a Qwen server has loaded (empty when idle or unreachable).
_qwen_loaded() {
  curl -fsS -m 3 "http://$1/api/ps" 2>/dev/null |
    grep -o '"name": *"[^"]*"' | sed 's/^"name": *"//; s/"$//'
  return 0 # callers run under set -e -o pipefail; no answer means nothing loaded
}

# Return 1 (with a message on stderr) while a Qwen server has a model loaded.
# start_server.sh starts nicole only then.
refuse_if_qwen_holds_gpu() {
  local host models held=""
  while IFS= read -r host; do
    models=$(_qwen_loaded "$host")
    [ -n "$models" ] && held="$held $(echo "$models" | tr '\n' ' ')"
  done < <(_qwen_servers)
  [ -z "$held" ] && return 0
  echo "qwen has a model loaded on the 5070 Ti:${held% }" >&2
  return 1
}

# Unload every model Qwen's servers hold (POST /api/generate with keep_alive 0; with one
# parallel slot the request waits behind a reply in progress), then wait until /api/ps is
# empty, up to $QWEN_UNLOAD_TIMEOUT seconds (300). The servers stay up, idle, so Qwen's
# sessions keep working and reload the model on their next request. Returns 1 (with a
# message on stderr) if a model is still loaded.
unload_qwen_models() {
  local timeout=${QWEN_UNLOAD_TIMEOUT:-300} host model hosts=() left start
  start=$SECONDS
  while IFS= read -r host; do hosts+=("$host"); done < <(_qwen_servers)
  for host in "${hosts[@]}"; do
    while IFS= read -r model; do
      [ -n "$model" ] || continue
      echo "unloading qwen model $model" >&2
      curl -fsS -m "$timeout" -X POST "http://$host/api/generate" \
        -d "{\"model\":\"$model\",\"keep_alive\":0}" >/dev/null 2>&1 || true
    done < <(_qwen_loaded "$host")
  done
  while :; do
    left=""
    for host in "${hosts[@]}"; do
      left="$left$(_qwen_loaded "$host" | tr '\n' ' ')"
    done
    [ -z "$left" ] && return 0
    [ $((SECONDS - start)) -ge "$timeout" ] && break
    sleep 1
  done
  echo "qwen model still loaded after ${timeout}s: ${left% }; Charlie not switched" >&2
  return 1
}
