#!/bin/sh
# From a clean, donor-free checkout, check both readers and reprice the panel.
# Optional arguments are a repository URL or local path, then the expected SHA.
set -eu
src=${1:-"$(git rev-parse --show-toplevel)"}
expected=${2:-"$(git rev-parse HEAD)"}
interpreter=$(command -v "${PYTHON:-python3}")
case "$interpreter" in
    /*) ;;
    *) interpreter="$PWD/$interpreter" ;;
esac
mkdir -p work
root=$(mktemp -d "$PWD/work/separate-XXXXXX")
printf 'Isolated verification directory %s\n' "$root"
case "$src" in
    https://*) git clone --quiet --filter=blob:none --no-checkout "$src" "$root/checkout" ;;
    *) git clone --quiet --no-checkout --no-local "$src" "$root/checkout" ;;
esac
mkdir "$root/home"
cd "$root/checkout"
git sparse-checkout init --no-cone
git sparse-checkout set --no-cone '/mt/' '/weights/' '/evidence/meter.json' \
    '/evidence/procedures/00-transfer.json' '/evidence/rollouts/test/attention-3563-0/' \
    '/evidence/rollouts/test/gru-3563-0/'
git checkout --quiet --detach "$expected"
test "$(git rev-parse HEAD)" = "$expected"
test -z "$(git status --porcelain)"
test ! -e donor
test ! -e evidence/discovery
test ! -e work
# Materialize a second copy containing only the selected revision's input
# files. No Git maintenance directory or history travels to this copy.
mkdir "$root/export"
git archive -o "$root/inputs.tar" "$expected" -- mt weights evidence/meter.json \
    evidence/procedures/00-transfer.json evidence/rollouts/test/attention-3563-0 \
    evidence/rollouts/test/gru-3563-0
tar -xf "$root/inputs.tar" -C "$root/export"
test ! -e "$root/export/.git"
test ! -e "$root/export/donor"
test ! -e "$root/export/evidence/discovery"
offline_replay() {
    env -i HOME="$root/home" PATH='/usr/bin:/bin' LANG=C LC_ALL=C \
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$interpreter" -s -B -m mt.replay "$@"
}
for model in attention gru; do
    offline_replay --model "$model" >"$root/$model.json"
    cat "$root/$model.json"
    (cd "$root/export" && offline_replay --model "$model" --whole) >"$root/$model-whole.json"
    cat "$root/$model-whole.json"
done
test -z "$(git status --porcelain)"
printf 'Verified SHA %s\n' "$expected"
