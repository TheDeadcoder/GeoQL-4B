#!/usr/bin/env bash
# Prepare an Ubuntu machine with an NVIDIA GPU for rl/job.py. Run it as root in the unpacked bundle of rl/pack.sh:
#   bash rl/setup.sh
# It installs the packages of rl/requirements.txt into venv/ and checks the GPU, builds the pinned Overpass release in
# /app, where geoql-env's local engine mode expects it, and builds the worlds and witness worlds of the benchmark and of
# the RL tasks for training and dev. It fails unless every gold answer equals its lock. Run it again after a failure;
# finished parts are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
OVERPASS=0.7.62.11
RULES_SHA256=e2a1e4d59cc665c6079bed0edd3c0f9a5fb46a29777c3a1e4c57dcdc91434f9b
mkdir -p out/logs work

echo "== Python packages and GPU"
command -v uv > /dev/null || pip install -q uv
[ -x venv/bin/python ] || uv venv -q --python 3.11 venv
uv pip install -q --python venv/bin/python -r rl/requirements.txt
uv pip install -q --python venv/bin/python --no-deps -e geoql-env
venv/bin/python - << 'PY'
import torch, transformers, trl, vllm
x = torch.ones(8, 8, device="cuda", dtype=torch.bfloat16)
assert (x @ x).sum().item() == 512
print(torch.cuda.get_device_name(0), "torch", torch.__version__, "vllm", vllm.__version__, "trl", trl.__version__,
      "transformers", transformers.__version__)
PY

echo "== Overpass $OVERPASS"
apt-get -qq update > /dev/null
apt-get -qq install -y osmium-tool liblz4-dev libexpat1-dev zlib1g-dev build-essential curl > /dev/null
if [ ! -x /app/bin/osm3s_query ]; then
  curl -sfL -o work/osm3s.tar.gz "https://dev.overpass-api.de/releases/osm-3s_v$OVERPASS.tar.gz"
  sha256sum work/osm3s.tar.gz
  tar xzf work/osm3s.tar.gz -C work
  (cd "work/osm-3s_v$OVERPASS" && ./configure --prefix=/app --enable-lz4 > /dev/null \
    && make -j"$(nproc)" > /dev/null && make install > /dev/null)
fi
echo "$RULES_SHA256  areas.osm3s" | sha256sum -c -
mkdir -p /app/etc/rules && cp areas.osm3s /app/etc/rules/areas.osm3s
/app/bin/osm3s_query --version

echo "== worlds and witness worlds"
export GEOQL_ENGINE=local
geoql=$PWD/venv/bin/geoql-env logs=$PWD/out/logs
cd geoql-env
"$geoql" worlds build > "$logs/worlds.log" 2>&1
"$geoql" gold > "$logs/gold-benchmark.log" 2>&1 &
benchmark=$!
"$geoql" generate --check train dev --jobs "$(nproc)" | tee "$logs/gold-generated.log"
wait "$benchmark" || { grep -E "DIFFERS|not in the lock" "$logs/gold-benchmark.log" | head; exit 1; }
echo "SETUP DONE: every gold answer equals its lock"
