#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Sourced by noninteractive bash in the disposable job container.
# Iluvatar's image startup hook can reselect its bundled FlagTree after
# setup has verified the pinned wheel. Keep the checkout's exported SDK paths.
if [[ "${FLAGOS_ACCELERATOR:-}" != iluvatar &&
      -n "${TORCH_FL_PREVIOUS_BASH_ENV:-}" && "$TORCH_FL_PREVIOUS_BASH_ENV" != "$BASH_ENV" && -f "$TORCH_FL_PREVIOUS_BASH_ENV" ]]; then
  # shellcheck source=/dev/null
  source "$TORCH_FL_PREVIOUS_BASH_ENV"
fi
if [[ -n "${TORCH_FL_CPU_PYTHON:-}" ]]; then
  if [[ ! -x "$TORCH_FL_CPU_PYTHON" ]]; then
    echo "Missing CPU Torch interpreter: $TORCH_FL_CPU_PYTHON" >&2
    exit 1
  fi
  if [[ "${PATH%%:*}" != "${TORCH_FL_CPU_PYTHON%/*}" ]]; then
    export PATH="${TORCH_FL_CPU_PYTHON%/*}:$PATH"
  fi
fi
