#!/usr/bin/env bash
# submit.sh - submit an Azure ML job from a committed, pushed state, so the run records its exact code.
#
#   bash aml/submit.sh aml/job-validate.yml
#   bash aml/submit.sh aml/job-final.yml inputs.setting=medium
#
# Refuses to submit if anything in aml/ is changed or uncommitted. Passes the commit to the job as
# inputs.git_commit (logged as an MLflow param and tag), then streams the log.
# Needs RG and WS (from ~/Lab-09/.env). The job name is appended to ~/dubai-rent-jobs.log.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
YML=${1:?usage: bash aml/submit.sh <job.yml> [inputs.name=value ...]}
shift
: "${RG:?RG is empty - run: source ~/Lab-09/.env}"
: "${WS:?WS is empty - run: source ~/Lab-09/.env}"

if [ -n "$(git status --porcelain -- aml)" ]; then
  echo "STOP: aml/ has changes that are not committed. The job must run committed code:"
  git status --short -- aml
  exit 1
fi
COMMIT=$(git rev-parse HEAD)
git fetch -q origin 2>/dev/null || true
if [ -z "$(git branch -r --contains "$COMMIT" 2>/dev/null)" ]; then
  echo "WARNING: commit ${COMMIT:0:7} is not on GitHub yet. Run git push after this, so the commit can be found."
fi
if grep -q "__CHOSEN__" "$YML" && [[ " $* " != *" inputs.setting="* ]]; then
  echo "STOP: $YML needs inputs.setting=<name> from the validate job's chosen.json"
  exit 1
fi

JOB=$(az ml job create -f "$YML" -g "$RG" -w "$WS" --set inputs.git_commit="$COMMIT" "$@" --query name -o tsv)
echo "$(date -u +%FT%TZ) $YML $JOB ${COMMIT:0:7} $*" >> ~/dubai-rent-jobs.log
echo "job: $JOB   commit: ${COMMIT:0:7}   (saved in ~/dubai-rent-jobs.log)"
echo "studio: ml.azure.com -> Jobs -> dubai-rent-phase2 -> $JOB"
az ml job stream -n "$JOB" -g "$RG" -w "$WS" || echo "(log viewer stopped; the job keeps running - check the studio)"
az ml job show -n "$JOB" -g "$RG" -w "$WS" --query status -o tsv
