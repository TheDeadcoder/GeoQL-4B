#!/usr/bin/env bash
# Write work/bundle.tar with all that a GPU machine needs besides downloads: the training code and data of this
# repository, geoql-env's committed source, its RL tasks for training and dev, and the area rules of the pinned engine
# image. The test tasks are left out on purpose: no machine that trains may have them.
#   bash rl/pack.sh [GEOQL_ENV]      # default: ../geoql-env; needs Docker
# SOURCE in the bundle names the commits. On the machine: tar xf bundle.tar, bash rl/setup.sh, then rl/job.py.
set -euo pipefail
cd "$(dirname "$0")/.."
env=$(cd "${1:-../geoql-env}" && pwd)
export COPYFILE_DISABLE=1
bundle=$PWD/work/bundle.tar
mkdir -p work

image=$(sed -n 's/^image: //p' "$env/configs/engine.yaml")
docker run --rm --entrypoint cat "$image" /app/etc/rules/areas.osm3s > work/areas.osm3s
grep -q "^RULES_SHA256=$(shasum -a 256 work/areas.osm3s | cut -d' ' -f1)$" rl/setup.sh

changed=$(git status --porcelain -uall rl scripts | wc -l)
{
  echo "GeoQL-4B $(git rev-parse HEAD), files in rl and scripts that differ from it: $((changed))"
  echo "geoql-env $(git -C "$env" rev-parse HEAD)"
} > work/SOURCE

git -C "$env" archive --format=tar --prefix=geoql-env/ -o "$bundle" HEAD -- . ':(exclude)baselines'
tar --no-xattrs --exclude .DS_Store -s '|^data|geoql-env/data|' -rf "$bundle" -C "$env" data/rl-tasks/{train,dev}
tar --no-xattrs --exclude .DS_Store --exclude __pycache__ -rf "$bundle" rl \
  scripts/{reward,env_prompts,env_grade,env_grpo,score_offline}.py \
  data_out/{sft_train,onl_dev_prompts}.jsonl OverpassNL/dataset/dataset/dataset.dev.query
tar --no-xattrs -rf "$bundle" -C work areas.osm3s SOURCE
cat work/SOURCE
shasum -a 256 "$bundle"
