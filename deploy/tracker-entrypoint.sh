#!/bin/sh
set -eu
if [ -z "${MX_INTEGRATION_TOKEN:-}" ]; then
    echo "MX_INTEGRATION_TOKEN is required" >&2
    exit 1
fi
if [ "${TRACKER_REQUIRE_CUDA:-0}" = 1 ]; then
    python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: check NVIDIA driver and Container Toolkit"; x = torch.ones(1, device="cuda:0"); print("GPU:", torch.cuda.get_device_name(0), "CUDA:", torch.version.cuda, "probe:", (x + x).item())'
fi
exec "$@"
