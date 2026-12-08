#!/usr/bin/env bash
# Qwen wins vs TTS: `qwen` (OpenCode) writes ${XDG_STATE_HOME:-~/.local/state}/qwen/locks/<pid>
# while it holds the GPUs and removes it on exit. Source this and call refuse_if_qwen_holds_gpu;
# it returns 1 (with a message on stderr) while any lock names a live pid. A lock whose pid is
# gone is stale: removed, and it does not block.
refuse_if_qwen_holds_gpu() {
  local dir=${XDG_STATE_HOME:-$HOME/.local/state}/qwen/locks f pid live=0
  for f in "$dir"/*; do
    [ -f "$f" ] || continue
    pid=${f##*/}
    case $pid in '' | *[!0-9]*) continue ;; esac
    if kill -0 "$pid" 2>/dev/null; then
      live=$((live + 1))
    else
      rm -f -- "$f"
    fi
  done
  [ "$live" -eq 0 ] && return 0
  echo "qwen is using the GPU ($live session(s)); close them or run \`qwen stop\`" >&2
  return 1
}

# Stop Qwen's model server when it holds a GPU lock but no model: an idle server (its model
# dropped after keep-alive) uses no GPU memory, yet its lock lives as long as it does, so
# without this homo is refused for hours after Qwen work ends. Only `ollama-server` locks
# qualify; a running qwen session's own lock still blocks. Qwen's next start brings the
# server back and drops Charlie again.
release_idle_qwen_server() {
  local dir=${XDG_STATE_HOME:-$HOME/.local/state}/qwen/locks f pid host ps
  for f in "$dir"/*; do
    [ -f "$f" ] || continue
    [ "$(cat "$f" 2>/dev/null)" = ollama-server ] || continue
    pid=${f##*/}
    case $pid in '' | *[!0-9]*) continue ;; esac
    kill -0 "$pid" 2>/dev/null || continue
    host=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^OLLAMA_HOST=//p')
    [ -n "$host" ] || continue
    ps=$(curl -fsS -m 3 "http://${host#http://}/api/ps" 2>/dev/null) || continue
    case $ps in *'"models":[]'*) ;; *) continue ;; esac
    kill "$pid" 2>/dev/null && rm -f -- "$f" && echo "stopped idle qwen server (pid $pid, no model loaded)" >&2
  done
  return 0
}
