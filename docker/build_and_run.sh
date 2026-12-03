#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Build the cone_perception image (if needed) and start the container.

  ./docker/build_and_run.sh              build + run in the foreground (Ctrl-C stops it)
  ./docker/build_and_run.sh --no-build   skip the build, just (re)start the container
  ./docker/build_and_run.sh --detach     run in the background, restarts after reboot
  ./docker/build_and_run.sh --logs       follow the logs of a detached container

Optional environment variables:
  PARAMS=/path/to/cone.yaml        parameter file (default: ~/cone.yaml if it exists, else the image's built-in one)
  L4T_MINOR=6 L4T_REVISION=6.5     must match `cat /etc/nv_tegra_release` on the Jetson
USAGE
}

L4T_MINOR="${L4T_MINOR:-6}"
L4T_REVISION="${L4T_REVISION:-6.5}"
IMAGE="${IMAGE:-cone_perception:xavier}"
NAME="${NAME:-cone_perception}"

BUILD=1
DETACH=0
LOGS=0
for arg in "$@"; do
  case "$arg" in
    --no-build) BUILD=0 ;;
    --detach)   DETACH=1 ;;
    --logs)     LOGS=1 ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "Unknown option: $arg (use --help)"; exit 1 ;;
  esac
done

cd "$(dirname "$(readlink -f "$0")")/.."

if [[ $EUID -ne 0 ]] && ! docker info >/dev/null 2>&1; then
  echo "Docker needs sudo, re-running with sudo..."
  exec sudo -E "$0" "$@"
fi

REAL_USER="${SUDO_USER:-$USER}"
USER_HOME="$(getent passwd "$REAL_USER" | cut -d: -f6)"

if [[ "$LOGS" == "1" ]]; then
  exec docker logs -f "$NAME"
fi

if [[ "$BUILD" == "1" ]]; then
  echo "==> Building image $IMAGE (L4T 35.$L4T_MINOR, revision $L4T_REVISION)"
  docker build -f docker/Dockerfile -t "$IMAGE" \
    --build-arg L4T_MINOR="$L4T_MINOR" --build-arg L4T_REVISION="$L4T_REVISION" .
fi

mkdir -p models
if [[ ! -f models/1280.engine ]]; then
  if [[ -f models/1280.onnx ]]; then
    echo "==> models/1280.engine not found, building it from models/1280.onnx (takes a few minutes)"
    docker run --rm --runtime nvidia -v "$PWD/models":/models "$IMAGE" \
      /usr/src/tensorrt/bin/trtexec --onnx=/models/1280.onnx --saveEngine=/models/1280.engine --fp16
  else
    echo "ERROR: put 1280.onnx in $PWD/models/ first (no 1280.engine or 1280.onnx found)."
    exit 1
  fi
fi

if [[ -z "${PARAMS:-}" && -f "$USER_HOME/cone.yaml" ]]; then
  PARAMS="$USER_HOME/cone.yaml"
fi
if [[ -n "${PARAMS:-}" ]]; then
  echo "==> Using parameter file: $PARAMS"
  export PARAMS
else
  echo "==> No ~/cone.yaml found, using the config baked into the image"
fi

docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "==> Starting container $NAME"
if [[ "$DETACH" == "1" ]]; then
  DETACH=1 ./docker/run.sh
  echo "Running in the background. Follow the output with:  ./docker/build_and_run.sh --logs"
else
  exec ./docker/run.sh
fi
