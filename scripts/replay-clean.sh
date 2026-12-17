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
git sparse-checkout set --no-cone '/mt/__init__.py' '/mt/budget.py' '/mt/collect.py' \
    '/mt/design.py' '/mt/format.py' '/mt/net.py' '/mt/play.py' '/mt/procedure.py' \
    '/mt/reader.py' '/mt/replay.py' '/mt/worlds.py' '/weights/' '/evidence/meter.json' \
    '/evidence/procedures/00-transfer.json' '/evidence/rollouts/test/attention-3563-0/' \
    '/evidence/rollouts/test/gru-3563-0/'
git checkout --quiet --detach "$expected"
export GIT_NO_LAZY_FETCH=1
test "$(git rev-parse HEAD)" = "$expected"
test -z "$(git status --porcelain)"
test ! -e donor
test ! -e evidence/discovery
test ! -e work
# Materialize a second copy containing only the selected revision's input
# files. No Git maintenance directory or history travels to this copy.
mkdir "$root/export"
# Archiving a revision with git archive can lazily download unrelated blobs.
# Copy only the sparse files already checked out, with no additional fetch.
COPYFILE_DISABLE=1 tar -cf "$root/inputs.tar" mt weights evidence/meter.json \
    evidence/procedures/00-transfer.json evidence/rollouts/test/attention-3563-0 \
    evidence/rollouts/test/gru-3563-0
tar -xf "$root/inputs.tar" -C "$root/export"
test ! -e "$root/export/.git"
test ! -e "$root/export/donor"
test ! -e "$root/export/evidence/discovery"
case "$src" in
    https://*)
        git ls-tree -r HEAD -- donor evidence/discovery evidence/reference_feedback/discovery \
            | awk '$2=="blob" {print $3}' | sort -u >"$root/donor-ids"
        test -s "$root/donor-ids"
        git cat-file --batch-all-objects --batch-check='%(objectname)' \
            | sort -u >"$root/local-ids"
        test -s "$root/local-ids"
        test -z "$(comm -12 "$root/donor-ids" "$root/local-ids")"
        printf 'No donor code or discovery blobs in the partial clone.\n'
        ;;
esac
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
"$interpreter" -I -B -S - "$root" "$expected" <<'PY'
import json
from pathlib import Path
import sys

root, revision = Path(sys.argv[1]), sys.argv[2]
results = [json.loads((root / (name + ".json")).read_text()) for name in
           ("attention", "attention-whole", "gru", "gru-whole")]
meter = results[0]["panel_macs"]
for r in results:
    if not r["matches"] or r["donor_loaded"] or r["api_usd"] or r["panel_macs"] != meter:
        raise RuntimeError("Inconsistent replay")
summary = {
    "sha": revision, "clean_before_and_after": True, "donor_files_in_work_tree": False,
    "git_free_export": True, "panel_macs": meter, "runs": results,
    "donor_blobs_in_local_git_storage": None,
}
if (root / "donor-ids").exists():
    donors = set((root / "donor-ids").read_text().splitlines())
    present = set((root / "local-ids").read_text().splitlines())
    summary["donor_blobs_in_local_git_storage"] = len(donors & present)
    summary["donor_blob_ids_checked"] = len(donors)
(root / "verification.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
PY
printf 'Verified SHA %s\n' "$expected"
