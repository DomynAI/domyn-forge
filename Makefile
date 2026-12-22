# Tests in each environment: the project one and the vLLM one.
#
#   make test                        # everything that runs in the project environment
#   make test-vllm                   # the vLLM tests
#   make test-all                    # both
#   make test PYTEST_ARGS='-m "not integration"'
#   make test TORCH=cuda             # force the PyTorch build (cuda or rocm)

PYTEST_ARGS ?=
PYTEST = pytest -p no:logging -rfs

# The PyTorch build for the project environment: rocm on machines with the AMD GPU driver (/dev/kfd), cuda elsewhere.
TORCH ?= $(if $(wildcard /dev/kfd),rocm,cuda)
# torch-cuda is a default group; --no-group wins over --group in uv, so drop it only when switching to ROCm.
TORCH_GROUPS = $(if $(filter rocm,$(TORCH)),--no-group torch-cuda --group torch-rocm)

.PHONY: test test-vllm test-all

test:
	uv run --locked $(TORCH_GROUPS) $(PYTEST) $(PYTEST_ARGS) tests/

test-vllm:
	UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --locked --group vllm --no-group torch-cuda \
		$(PYTEST) $(PYTEST_ARGS) tests/test_deployed_checkpoint.py -k vllm

test-all:
	$(MAKE) -k test $(if $(filter rocm,$(TORCH)),,test-vllm)
