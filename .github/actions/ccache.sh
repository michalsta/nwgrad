#!/usr/bin/env bash
# ccache for CI: the shared half of .github/actions/ccache-setup and ccache-save.
#
#   ccache.sh install <cache id>       pinned ccache binary; CCACHE_BIN, CCACHE_DIR, CCACHE_KEY* env
#   ccache.sh configure <max size>     write CCACHE_DIR/ccache.conf (after the cache restore), zero stats
#   ccache.sh finish                   stats + hit rate, then drop what this run did not use
#   ccache.sh prune                    delete this ref's older saves of the same cache id
#
# Preprocessor mode (direct_mode = false): the key is the preprocessed source plus the flags that
# do not affect preprocessing, so -I paths that differ between builds (the Python headers, pip's
# throwaway build environment holding nanobind) and differing build directories do not break hits
# for units that never include those headers.  A hit returns the object the same compiler made
# from the same preprocessed text with the same code-generation flags; a miss runs the original,
# unmodified compile (ccache's default run_second_cpp).  Nothing about the flags changes.
set -euo pipefail

VERSION=4.14.3
tmp=$RUNNER_TEMP
[ "$RUNNER_OS" = Windows ] && tmp=$(cygpath -m "$RUNNER_TEMP")
ccache_bin() { echo "$tmp/ccache-bin/ccache$([ "$RUNNER_OS" = Windows ] && echo .exe)"; }

stat_of() {  # stat_of <id>: one counter from --print-stats (0 when absent)
    "$CCACHE_BIN" --print-stats | awk -v k="$1" '$1 == k { print $2; f = 1 } END { if (!f) print 0 }'
}

case $1 in
install)
    id=$2
    case "$RUNNER_OS-$RUNNER_ARCH" in
        Linux-X64)   asset=linux-x86_64-musl-static.tar.xz
                     sha=d553fac006ed93a37342cee9228cf4e13dd66690fa1a8075c54c7bace9b72ae6 ;;
        Linux-ARM64) asset=linux-aarch64-musl-static.tar.xz
                     sha=f13e56bdb02f62b6f08f54ac527a0a7674dff22ea607167f33621fe2f2ded37b ;;
        macOS-*)     asset=darwin.tar.gz   # universal binary
                     sha=764dd2a8100ff83e6bbd7b9a1e2016cc401be34bee8a70ea99698186622c34d5 ;;
        Windows-X64) asset=windows-x86_64.zip
                     sha=c845c3d65be81954c75659145a522a793a27586bf940c5dcfe18af33fa1a67dd ;;
        *) echo "::error::no pinned ccache for $RUNNER_OS-$RUNNER_ARCH"; exit 1 ;;
    esac
    name=ccache-$VERSION-${asset%%.tar.*}; name=${name%.zip}
    cd "$tmp"
    curl -fsSL --retry 5 -o "$name.archive" \
        "https://github.com/ccache/ccache/releases/download/v$VERSION/ccache-$VERSION-$asset"
    if command -v sha256sum >/dev/null; then got=$(sha256sum "$name.archive" | cut -d' ' -f1)
    else got=$(shasum -a 256 "$name.archive" | cut -d' ' -f1); fi
    [ "$got" = "$sha" ] || { echo "::error::ccache download checksum mismatch: $got"; exit 1; }
    case $asset in
        *.zip) python -m zipfile -e "$name.archive" . ;;
        *)     tar xf "$name.archive" ;;
    esac
    mkdir -p ccache-bin ccache
    mv "$name"/ccache* ccache-bin/
    rm -rf "$name" "$name.archive"
    "$(ccache_bin)" --version | head -1
    {
        echo "CCACHE_BIN=$(ccache_bin)"
        echo "CCACHE_DIR=$tmp/ccache"
        echo "CCACHE_KEY_PREFIX=ccache-v1-$id."
        echo "CCACHE_KEY=ccache-v1-$id.$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
        echo "CCACHE_T0=$(date +%s)"
    } >> "$GITHUB_ENV"
    echo "$tmp/ccache-bin" >> "$GITHUB_PATH"
    ;;
configure)
    # Written after the restore, so the settings are this checkout's, not the cached run's.
    # hash_dir = false only acts on -g builds (the Debug CI jobs; the wheels have no -g): their
    # pip-installed builds run in fresh temporary directories, which would otherwise miss on
    # every run.  The cost is a DW_AT_comp_dir naming another run's build directory.
    # compiler_check = content: Homebrew and MSYS2 reinstall the compiler on every run, so its
    # mtime says nothing; its contents do.
    cat > "$CCACHE_DIR/ccache.conf" <<EOF
max_size = $2
direct_mode = false
hash_dir = false
compiler_check = content
compression = true
EOF
    "$CCACHE_BIN" --zero-stats >/dev/null
    "$CCACHE_BIN" --show-config | grep -E '\) (cache_dir|max_size|direct_mode|hash_dir|compiler_check|compression) = ' || true
    echo "restored: $(du -sh "$CCACHE_DIR" | cut -f1) in $CCACHE_DIR"
    ;;
finish)
    # cibuildwheel's Linux containers write as root.
    if [ "$RUNNER_OS" = Linux ] && [ -n "$(find "$CCACHE_DIR" ! -user "$(id -u)" -print -quit)" ]; then
        sudo -n chown -R "$(id -u):$(id -g)" "$CCACHE_DIR"
    fi
    "$CCACHE_BIN" --show-stats -v || true
    hits=$(( $(stat_of direct_cache_hit) + $(stat_of preprocessed_cache_hit) ))
    miss=$(stat_of cache_miss)
    rate=$(awk -v h="$hits" -v m="$miss" 'BEGIN { printf "%.0f", (h + m) ? 100 * h / (h + m) : 0 }')
    # Keep only what this run used (a hit refreshes an entry's mtime), so the saved cache is one
    # build's worth and never accumulates objects of sources that have since changed.
    "$CCACHE_BIN" --evict-older-than "$(( $(date +%s) - CCACHE_T0 + 60 ))s" >/dev/null
    size=$(( $(stat_of cache_size_kibibyte) / 1024 ))
    files=$(stat_of files_in_cache)
    echo "::notice title=ccache ${CCACHE_KEY_PREFIX%.}::hits $hits / $(( hits + miss )) ($rate %), $size MiB in $files files after trimming to this run"
    ;;
prune)
    # This ref's earlier saves of the same cache id are superseded by the one just saved.
    gh cache list --ref "$GITHUB_REF" --key "$CCACHE_KEY_PREFIX" --limit 100 --json id,key \
        --jq ".[] | select(.key != \"$CCACHE_KEY\") | .id" |
    while read -r cache_id; do
        gh cache delete "$cache_id" && echo "deleted superseded cache $cache_id"
    done
    ;;
*) echo "usage: $0 install|configure|finish|prune" >&2; exit 2 ;;
esac
