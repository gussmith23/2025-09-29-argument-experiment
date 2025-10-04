#!/usr/bin/env bash

docker run -it \
  -e OPENAI_API_KEY="${OPENAI_API_KEY:?Set OPENAI_API_KEY}" \
  argument-experiment \
  --provider openai \
  --model gpt-4o-mini \
  --limit 0 \
  --max-rounds 5 \
  --personas "defensive,aggressive,passive,inventive" \
  --show-config \
  "$@"
