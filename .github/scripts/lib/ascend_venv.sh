# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# The Ubuntu CANN base ships python3-pip and 3.11 headers without ensurepip.
create_ascend_venv() {
  local python="$1" target="$2" tools="$2-bootstrap"
  if "$python" -c 'import ensurepip' 2>/dev/null; then
    "$python" -m venv --clear "$target"
    return
  fi
  /usr/bin/python3 -m pip install --no-cache-dir --only-binary=:all: \
    --target "$tools" --index-url "$PIP_INDEX_URL" virtualenv==20.35.4
  PYTHONPATH="$tools" /usr/bin/python3 -m virtualenv --clear --no-download \
    --python "$python" "$target"
}
