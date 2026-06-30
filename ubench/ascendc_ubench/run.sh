#!/bin/bash
set -e

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CANN_HOME=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}
SOC_VERSION=${SOC_VERSION:-Ascend910_9362}

source "${CANN_HOME}/set_env.sh"

cd "${ROOT_DIR}"
rm -rf build
cmake -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DRUN_MODE=npu \
  -DSOC_VERSION="${SOC_VERSION}" \
  -DASCEND_CANN_PACKAGE_PATH="${CANN_HOME}"
cmake --build build --target ascendc_ubench_npu -j

mkdir -p results
export LD_LIBRARY_PATH="${ROOT_DIR}/build/lib:${LD_LIBRARY_PATH:-}"
if [ "$#" -gt 0 ]; then
  ./ascendc_ubench_npu "$1" "${2:-20}" "${3:-5}" "${4:-1.5}" "results/$1.json"
else
  for p in S1 S2 S3 V1 V2 V3 V4 V5 C1 C2 C3 C4 C5 M1 M2 M3 M4 M5 M6 M7 M8; do
    ./ascendc_ubench_npu "$p" 20 5 1.5 "results/$p.json"
  done
fi
