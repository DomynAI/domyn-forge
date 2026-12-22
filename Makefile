# Tests in each environment: the project one and the vLLM one.
#
#   make test                        # everything that runs in the project environment
#   make test-vllm                   # the vLLM tests
#   make test-hf-model-card          # the HF tests with the transformers version of the model card
#   make test-all                    # all of them
#   make test PYTEST_ARGS='-m "not integration"'
#   make test TORCH=cuda             # force the PyTorch build (cuda or rocm)
#   make test TRANSFORMERS=5.23.0    # another transformers version, without changing the lock

PYTEST_ARGS ?=
PYTEST = pytest -p no:logging -rfs

TRANSFORMERS ?=
WITH = $(if $(TRANSFORMERS),--with transformers==$(TRANSFORMERS))
# The version the model card on the Hub tells users to install.
MODEL_CARD_TRANSFORMERS = 5.16.1
HF_TESTS = tests/test_hf_conversion.py tests/test_hf_generation.py tests/test_deployed_checkpoint.py

# The PyTorch build for the project environment: rocm on machines with the AMD GPU driver (/dev/kfd), cuda elsewhere.
TORCH ?= $(if $(wildcard /dev/kfd),rocm,cuda)
# torch-cuda is a default group; --no-group wins over --group in uv, so drop it only when switching to ROCm.
TORCH_GROUPS = $(if $(filter rocm,$(TORCH)),--no-group torch-cuda --group torch-rocm)

.PHONY: test test-vllm test-hf-model-card test-all

test:
	uv run --locked $(TORCH_GROUPS) $(WITH) $(PYTEST) $(PYTEST_ARGS) tests/

test-vllm:
	UV_PROJECT_ENVIRONMENT=.venv-vllm uv run --locked --group vllm --no-group torch-cuda $(WITH) \
		$(PYTEST) $(PYTEST_ARGS) tests/test_deployed_checkpoint.py -k vllm

test-hf-model-card:
	uv run --locked $(TORCH_GROUPS) --with transformers==$(MODEL_CARD_TRANSFORMERS) $(PYTEST) $(PYTEST_ARGS) $(HF_TESTS)

test-all:
	$(MAKE) -k test test-hf-model-card $(if $(filter rocm,$(TORCH)),,test-vllm)
