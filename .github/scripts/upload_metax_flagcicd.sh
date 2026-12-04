#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ -z "${FLAGCICD_API_TOKEN:-}" ]]; then
  echo '::warning::FLAGCICD_API_TOKEN is unavailable. Reports remain in GitHub artifacts.'
  exit 0
fi
if [[ -z "${METAX_HARDWARE_RUNNER:-}" ]]; then
  echo '::warning::MetaX hardware runner identity is unavailable.'
  exit 0
fi

scratch="$(mktemp -d "${RUNNER_TEMP:?}/metax-flagcicd.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
endpoint=https://flagcicd.flagos.net/flagcicd/api/v1/cicd/metrics/

post_report() {
  local type="$1" job="$2" outcome="$3"
  local directory="raw/$type" filename="$type-metax.json" status
  if [[ "$outcome" != success ]]; then
    return 0
  fi
  local -a reports=()
  if [[ -d "$directory" ]]; then
    mapfile -d '' -t reports < <(find "$directory" -type f -name "$filename" -print0)
  fi
  if (( ${#reports[@]} != 1 )); then
    echo "::warning::Expected one $filename in its GitHub artifact."
    return 0
  fi
  if ! cp -- "${reports[0]}" "$scratch/$filename"; then
    echo "::warning::Could not stage $filename for upload."
    return 0
  fi

  local -a arguments=(
    --noproxy '*' --proto '=https' --connect-timeout 8 --max-time 45
    --silent --show-error --output /dev/null --write-out '%{http_code}'
    --form-string 'file_format=json' --form-string "file_type=$type"
    --form-string 'is_zipped=false' --form-string "git_project_name=$GITHUB_REPOSITORY"
    --form-string "workflow_name=$GITHUB_WORKFLOW" --form-string "job_name=$job"
    --form-string "runner_name=$METAX_HARDWARE_RUNNER" --form-string "run_id=$GITHUB_RUN_ID"
    --form "file=@$scratch/$filename"
    --header "Authorization: Bearer $FLAGCICD_API_TOKEN"
  )
  if [[ -n "${FLAGCICD_PR_ID:-}" ]]; then
    arguments+=(--form-string "pr_id=$FLAGCICD_PR_ID")
  fi
  if status=$(curl "${arguments[@]}" "$endpoint"); then
    if [[ "$status" == 2[0-9][0-9] ]]; then
      echo "Uploaded MetaX $type report (HTTP $status)."
    else
      echo "::warning::MetaX $type report upload returned HTTP $status."
    fi
  else
    echo "::warning::Could not upload the MetaX $type report."
  fi
}

post_report pytest integration-tests-metax "${METAX_PYTEST_OUTCOME:-}"
post_report coverage coverage-metax "${METAX_COVERAGE_OUTCOME:-}"
