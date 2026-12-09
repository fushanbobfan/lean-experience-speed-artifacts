#!/usr/bin/env bash
# One experience slice end to end, three shards at a time: the task list, root goals and human proofs, and the
# uniform search that makes the experience; then a pilot run into the given folder. Each step resumes where it
# stopped; run from anywhere.
#   bash scripts/run_experience_chain.sh 4 35 pilot-v3
set -u
SLICE=$1; OFFSET=$2; PILOT=$3
cd "$(dirname "$0")/.."
mkdir -p runs
stamp() { date +%H:%M:%S; }

if [ ! -f data/slice$SLICE-tasks.json ]; then
  echo "$(stamp) build slice $SLICE"
  python scripts/build_slice.py --slice $SLICE --offset $OFFSET --workers 2 > runs/build-slice$SLICE.log 2>&1 || exit 1
fi

echo "$(stamp) extract"
for i in 0 1 2; do python scripts/extract_experience.py --slice $SLICE --shard $i --shards 3 > runs/extract$SLICE-$i.log 2>&1 & done
wait
python scripts/merge_parts.py experience-slice$SLICE || exit 1

echo "$(stamp) search"
for i in 0 1 2; do python scripts/search_experience.py --slice $SLICE --budget 512 --shard $i --shards 3 > runs/search$SLICE-$i.log 2>&1 & done
wait
python scripts/merge_parts.py slice$SLICE-found || exit 1

echo "$(stamp) pilot into $PILOT"
python scripts/pilot.py --out $PILOT > runs/$PILOT.log 2>&1
echo "$(stamp) done, exit $?"
