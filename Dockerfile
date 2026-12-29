# Installed Core and local stdio harness. No robot devices or network listeners.
ARG ROSCLAW_PYTHON_IMAGE=python:3.12-slim
FROM ${ROSCLAW_PYTHON_IMAGE} AS builder
WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY plugins/powercontext-physical ./plugins/powercontext-physical
COPY plugins/rosclaw-harness ./plugins/rosclaw-harness
COPY configs ./configs
COPY benchmarks/memory ./benchmarks/memory
COPY benchmarks/simforge/schema ./benchmarks/simforge/schema
COPY benchmarks/simforge/suites/core_v1 ./benchmarks/simforge/suites/core_v1
COPY worker_plugins/lerobot_policy_rosclaw_rh56 ./worker_plugins/lerobot_policy_rosclaw_rh56
COPY e-urdf-zoo ./e-urdf-zoo
COPY src ./src

RUN python -m venv /opt/rosclaw
ENV PATH=/opt/rosclaw/bin:$PATH
ARG ROSCLAW_BUILD_COMMIT
RUN python - <<'PY'
import json
import os
import re
from pathlib import Path

stamp = Path("src/rosclaw/_build_stamp.json")
stamp.unlink(missing_ok=True)
if commit := os.getenv("ROSCLAW_BUILD_COMMIT"):
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("Expected a full Git commit ID")
    stamp.write_text(json.dumps({"commit": commit}) + "\n")
PY
RUN pip install --no-cache-dir --no-compile . && pip check

FROM ${ROSCLAW_PYTHON_IMAGE}
COPY --from=builder /opt/rosclaw /opt/rosclaw
RUN useradd --create-home --user-group rosclaw && \
    install -d -m 0700 -o rosclaw -g rosclaw /home/rosclaw/.rosclaw
ENV PATH=/opt/rosclaw/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ROSCLAW_HOME=/home/rosclaw/.rosclaw
USER rosclaw
WORKDIR /home/rosclaw
ENTRYPOINT ["rosclaw"]
CMD ["daemon", "serve"]
