#!/usr/bin/env sh
set -eu

DEFAULT_REPO="https://github.com/ducmanh-jr/Multi-Agent_RAG.git"
TARGET_DIR="${TARGET_DIR:-/kaggle/working/Multi-Agent_RAG}"
ARG="${1:-}"

resolve_branch() {
    case "$1" in
        ""|m) echo "main" ;;
        d) echo "develop" ;;
        dm) echo "dev/ducmanh" ;;
        dmc|dc) echo "dev/ducmanh-conti" ;;
        tm) echo "tatmanh" ;;
        r) echo "refactor/assistant-core-reconstruction" ;;
        aa) echo "animotion-agent" ;;
        e1) echo "experiment/model-training" ;;
        e2) echo "experiment/training-round-2" ;;
        *) echo "$1" ;;
    esac
}

resolve_repo() {
    case "$1" in
        http://*|https://*|git@*) echo "$1" ;;
        */*) echo "https://github.com/$1.git" ;;
        *) echo "https://github.com/$1/Multi-Agent_RAG.git" ;;
    esac
}

REPO_URL="${R:-$DEFAULT_REPO}"
BRANCH="${B:-}"

if [ -n "$ARG" ]; then
    case "$ARG" in
        *@*)
            RAW_REPO="${ARG%@*}"
            RAW_BRANCH="${ARG##*@}"
            REPO_URL="$(resolve_repo "$RAW_REPO")"
            BRANCH="$(resolve_branch "$RAW_BRANCH")"
            ;;
        *)
            BRANCH="$(resolve_branch "$ARG")"
            ;;
    esac
else
    BRANCH="$(resolve_branch "$BRANCH")"
fi

case "$REPO_URL" in
    http://*|https://*|git@*) ;;
    *) REPO_URL="$(resolve_repo "$REPO_URL")" ;;
esac

echo "=========================================================================="
echo "[KAGGLE BOOT] Repo: $REPO_URL"
echo "[KAGGLE BOOT] Branch: $BRANCH"
echo "[KAGGLE BOOT] Dir: $TARGET_DIR"
echo "=========================================================================="

if [ ! -d "$TARGET_DIR/.git" ]; then
    if [ -e "$TARGET_DIR" ]; then
        rm -rf "$TARGET_DIR"
    fi
    git clone -q --depth 1 --single-branch --branch "$BRANCH" "$REPO_URL" "$TARGET_DIR"
else
    git -C "$TARGET_DIR" remote set-url origin "$REPO_URL"
    git -C "$TARGET_DIR" fetch -q --depth 1 origin "$BRANCH"
    git -C "$TARGET_DIR" checkout -B "$BRANCH" "origin/$BRANCH"
    git -C "$TARGET_DIR" reset --hard -q "origin/$BRANCH"
fi

cd "$TARGET_DIR"

if [ ! -f "kaggle/run_kaggle.py" ]; then
    echo "[FATAL] kaggle/run_kaggle.py not found on branch $BRANCH!"
    exit 1
fi

echo "[INFO] Active commit: $(git rev-parse --short HEAD)"
echo "=========================================================================="
exec python3 -u kaggle/run_kaggle.py
