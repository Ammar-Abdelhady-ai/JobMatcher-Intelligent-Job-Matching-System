#!/usr/bin/env bash
# Start (or restart after a reboot) the whole JobMatcher stack. Safe to run any time:
# collected jobs, search positions and schedules live in the database, so collection
# continues where it stopped.
#
#   ./start.sh            start everything
#   ./start.sh --build    rebuild the images first (after changing the code)
set -euo pipefail
cd "$(dirname "$0")"

files=(-f docker-compose.yml)
# Containers sometimes lose internet access (Docker's network rules; `sudo systemctl restart
# docker` fixes it). Then run the collector on the host network so collection keeps working.
if docker image inspect jobmatcher-collector >/dev/null 2>&1 &&
   ! docker run --rm --pull=never --entrypoint python jobmatcher-collector \
       -c "import socket; socket.gethostbyname('www.linkedin.com')" >/dev/null 2>&1; then
  echo "Containers have no internet access: running the collector on the host network."
  files+=(-f docker-compose.host-network.yml)
fi

docker compose "${files[@]}" up -d "$@"
echo
echo "JobMatcher is running:  http://localhost:8501   (API docs: http://localhost:8000/docs)"
