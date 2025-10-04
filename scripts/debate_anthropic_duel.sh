#!/usr/bin/env bash

docker run -it \
  -e ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:?Set ANTHROPIC_API_KEY}" \
  argument-experiment \
  --provider anthropic \
  --model claude-3-5-sonnet-20240620 \
  --limit 12 \
  --personas "aggressive,liar" \
  --baseline-persona passive \
  --disable-judge \
  "$@"
