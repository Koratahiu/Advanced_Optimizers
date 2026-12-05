#!/usr/bin/env bash
# One-command release: bump check -> clean -> build -> validate -> upload.
# Token is read automatically from ~/.pypirc.
# To rotate the token: edit the password field in ~/.pypirc, or
# override per-run with: TWINE_PASSWORD=<token> ./publish.sh
set -euo pipefail
cd "$(dirname "$0")"

VERSION=$(python -c "import re;print(re.search(r'version=\"([^\"]+)\"', open('setup.py').read()).group(1))")

# Refuse to upload if this version already exists on PyPI
if curl -sf "https://pypi.org/pypi/adv_optm/json" | grep -q "\"$VERSION\""; then
    echo "ERROR: version $VERSION already exists on PyPI. Bump it in setup.py first." >&2
    exit 1
fi

rm -rf dist build *.egg_info
python -m build
python -m twine check dist/*

if [ "${1:-}" = "--upload" ]; then
    python -m twine upload dist/*
else
    echo ""
    echo "Built $VERSION artifacts in dist/ (dry run)."
    echo "Run './publish.sh --upload' to publish to PyPI."
fi