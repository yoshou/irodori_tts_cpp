#!/usr/bin/env bash
set -euo pipefail

repo_id="${IRODORI_ARTIFACT_REPO:-yoshou/irodori_tts_cpp_artifacts}"
local_dir="${1:-artifacts/irodori-500m-v2-voicedesign-test}"

if ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "error: huggingface-cli is required. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

mkdir -p "${local_dir}"
huggingface-cli download "${repo_id}" \
  --local-dir "${local_dir}" \
  --local-dir-use-symlinks False

echo "Artifacts downloaded to ${local_dir}"
