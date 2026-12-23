#!/usr/bin/env bash
# Publishes report.json to the orphan branch demo-reports (single commit, force-pushed). Needs GH_TOKEN and GITHUB_REPOSITORY.
set -e
d=$(mktemp -d)
python paper_report.py --events quarterly_events.jsonl --json > "$d/report.json"
cd "$d"
git init -q
git checkout -q -b demo-reports
git add report.json
git -c user.name=demo-bot -c user.email=demo-bot@users.noreply.github.com commit -q -m "demo-bot report"
git push -q -f "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" demo-reports
