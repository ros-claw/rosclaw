# Standalone ROS connector tests. No local ROS install or running bridge required.
# docker build -f docker/rosclaw-core.Dockerfile -t rosclaw-connectors .
# docker run --rm --network none rosclaw-connectors
ARG ROSCLAW_PYTHON_IMAGE=python:3.12-slim
FROM ${ROSCLAW_PYTHON_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /workspace/rosclaw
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
RUN pip install --no-cache-dir -e ".[ros-coverage]" pytest pytest-asyncio && pip check
COPY integrations/ros_probe ./integrations/ros_probe
COPY docker-compose.ros-test.yml docker-compose.ros1-test.yml ./
COPY docker/ros1-noetic-launch.launch ./docker/ros1-noetic-launch.launch
COPY tests/__init__.py tests/conftest.py ./tests/
COPY tests/connectors/ros ./tests/connectors/ros
COPY tests/daemon/test_server.py ./tests/daemon/test_server.py
COPY tests/fixtures/ros_expert ./tests/fixtures/ros_expert
COPY tests/benchmarks ./tests/benchmarks
COPY benchmarks/__init__.py ./benchmarks/__init__.py
COPY benchmarks/ros_expert_ablation ./benchmarks/ros_expert_ablation
RUN useradd --create-home --user-group rosclaw
USER rosclaw
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider", "-q", "tests/connectors/ros"]
