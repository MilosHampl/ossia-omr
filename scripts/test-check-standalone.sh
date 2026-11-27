#!/usr/bin/env bash
# Self-test of check-standalone.sh: a minimal clean tree passes, and each kind of leak, planted in a file of any extension, makes it fail.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$HERE/check-standalone.sh"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
base() {
  rm -rf "$tmp/t"; mkdir -p "$tmp/t"
  cp "$HERE/../LICENSE" "$tmp/t/LICENSE"
  printf 'notice\n' > "$tmp/t/NOTICE.md"; printf '# readme\n' > "$tmp/t/README.md"; printf 'offer\n' > "$tmp/t/SOURCE-OFFER.md"
  printf 'FROM scratch\nCOPY README.md /r\n' > "$tmp/t/Dockerfile"
}
base
OMR_CHECK_EXPORTED=1 bash "$CHECK" "$tmp/t" >/dev/null 2>&1 || { echo "FAIL: a clean tree was rejected" >&2; exit 1; }
n=0
for case in 'x.json|{"image": "/Users/someone/.cache/a.png"}' 'data.txt|/home/someone/x' 'noext|see ../../packages/io' 'n.md|gs://bucket/x' 'm.csv|someone@gmail.com'; do
  base
  file="${case%%|*}"; body="${case#*|}"
  printf '%s\n' "$body" > "$tmp/t/$file"
  if OMR_CHECK_EXPORTED=1 bash "$CHECK" "$tmp/t" >/dev/null 2>&1; then echo "FAIL: leak in $file was not caught: $body" >&2; exit 1; fi
  n=$((n+1))
done
base; printf 'owner-name-xyz\n' > "$tmp/t/y.txt"
if OMR_CHECK_EXTRA='owner-name-xyz' OMR_CHECK_EXPORTED=1 bash "$CHECK" "$tmp/t" >/dev/null 2>&1; then echo "FAIL: OMR_CHECK_EXTRA was ignored" >&2; exit 1; fi
base; printf 'x' > "$tmp/t/.env"
if OMR_CHECK_EXPORTED=1 bash "$CHECK" "$tmp/t" >/dev/null 2>&1; then echo "FAIL: .env was not caught" >&2; exit 1; fi
echo "ok: clean tree passes, $((n+1)) planted leaks fail"
