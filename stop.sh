#!/usr/bin/env bash
# Stop JobMatcher cleanly. The collector finishes its current job and saves its position;
# ./start.sh continues from there. (A plain shutdown or power cut is also safe: progress is
# saved as it goes, at most the last few jobs are fetched again.)
set -euo pipefail
cd "$(dirname "$0")"
docker compose -f docker-compose.yml -f docker-compose.host-network.yml stop
