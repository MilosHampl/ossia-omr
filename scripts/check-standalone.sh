#!/usr/bin/env bash
# Fails when a tree meant to be published as its own repository points outside itself or carries something it must not.
#
#   scripts/check-standalone.sh [dir]        # default: the service folder this script lives in, as it would be exported
#
# Checks (every text file whatever its extension, grep -I skips binaries; LICENSE, NOTICE.md and uv.lock are exempt: they quote other projects / hashes):
#   1. no path into the monorepo: ../  docs/specs  docs/deploy  docs/wip  packages/  apps/  fixtures/  pnpm  corepack
#   2. no operator-specific cloud identifiers or home directories: bucket and registry URLs, /Users/, /home/<name>; the exporter adds the owner's own identifiers
#   3. no secret-looking files (.env*, *.pem, *.key, credentials*) and no key material in text
#   4. required files exist: LICENSE (AGPL-3.0), NOTICE.md, README.md, SOURCE-OFFER.md, Dockerfile
#   5. the Dockerfile COPY sources all exist inside the tree
set -euo pipefail
DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$DIR"
fail=0
EXTRA="${OMR_CHECK_EXTRA:-}"  # extra egrep alternatives, supplied by export-public.sh so that no personal identifier is written into this file
bad() { echo "FAIL: $*" >&2; fail=1; }

for f in LICENSE NOTICE.md README.md SOURCE-OFFER.md Dockerfile; do [ -f "$f" ] || bad "missing $f"; done
grep -q "GNU AFFERO GENERAL PUBLIC LICENSE" LICENSE 2>/dev/null || bad "LICENSE is not the AGPL-3.0 text"

# a file list that excludes build junk; in an unexported service folder this check also skips the monorepo-only files
files() {
  find . -type f ! -path './.venv/*' ! -path './.git/*' ! -path '*/__pycache__/*' ! -name 'uv.lock' ! -name 'LICENSE' ! -name 'NOTICE.md' \
    ! -name '*.pyc' ! -name 'check-standalone.sh' ! -name 'test-check-standalone.sh'
}
if [ -z "${OMR_CHECK_EXPORTED:-}" ] && [ -f deploy.sh ]; then
  echo "note: checking the monorepo folder: deploy.sh and README.md are replaced or dropped by export-public.sh, so they are skipped" >&2
  skip() { grep -v -e '^\./deploy\.sh$' -e '^\./README\.md$' -e '^\./bench/render_corpus\.py$' -e '^\./bench/make_fixtures\.py$' -e '^\./bench/run_bench\.py$'; }
else
  skip() { cat; }
fi

while IFS= read -r f; do
  if grep -InE "${EXTRA:+($EXTRA)|}"'((^|[^"./a-z])\.\./|docs/(specs|deploy|wip)|packages/|apps/|fixtures/|pnpm|corepack|/Users/|/home/[a-z]|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY|gs://|\.pkg\.dev|\.iam\.gserviceaccount)' "$f" >/tmp/omr-check.$$ 2>/dev/null; then
    while IFS= read -r line; do bad "$f:$line"; done </tmp/omr-check.$$
  fi
done < <(files | skip)
rm -f /tmp/omr-check.$$

# e-mail addresses other than placeholders
while IFS= read -r f; do
  { grep -InE '[A-Za-z0-9._-]+@[A-Za-z0-9-]+\.[A-Za-z.]{2,}' "$f" || true; } | { grep -vE '@example\.|noreply@anthropic\.com|@storage\.googleapis\.com' || true; } | while IFS= read -r line; do echo "FAIL: $f:$line" >&2; touch /tmp/omr-check-fail.$$; done
done < <(files | skip)
if [ -e /tmp/omr-check-fail.$$ ]; then rm -f /tmp/omr-check-fail.$$; fail=1; fi

while IFS= read -r f; do bad "secret-looking file: $f"; done < <(find . -type f \( -name '.env*' -o -name '*.pem' -o -name '*.key' -o -name 'credentials*' -o -name '*.p12' \) ! -path './.venv/*' ! -path './.git/*')

# COPY sources in the Dockerfile must exist in the tree (stage copies with --from are not files of the context)
while read -r _ rest; do
  case "$rest" in --from=*) continue ;; esac
  set -- $rest
  n=$#; [ "$n" -ge 2 ] || continue
  for src in "${@:1:$((n-1))}"; do
    case "$src" in --*) continue ;; esac
    [ -e "$src" ] || bad "Dockerfile COPY source not in the tree: $src"
  done
done < <(grep -E '^COPY ' Dockerfile)

[ "$fail" = 0 ] && echo "ok: $DIR is self-contained" || exit 1
