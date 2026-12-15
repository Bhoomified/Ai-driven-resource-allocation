#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
opts=(--progress=plain)
if [[ -n "${KC_BUILD_CA:-}" ]]; then
    opts+=(--secret "id=ca,src=$KC_BUILD_CA")
fi
for image in demo-app operator loadgen brain; do
    context=.
    if [[ "$image" == demo-app || "$image" == loadgen ]]; then context="system/$image"; fi
    docker build "${opts[@]}" -t "kubecast-$image:dev" -f "system/$image/Dockerfile" "$context"
done
