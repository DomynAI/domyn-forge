# SPDX-FileCopyrightText: 2026 Domyn
# SPDX-License-Identifier: Apache-2.0

# The `litert` dependency group in a Linux x86_64 image, for scripts/litert/convert.py and its tests: LiteRT Torch
# supports Linux only, and the lock resolves for x86_64. The environment is installed at build time, from
# pyproject.toml and uv.lock only; the repository is mounted at /work at run time. See scripts/litert/README.md.
#
# From the repository root (the root .dockerignore keeps the build context to the two lock files):
#   podman build --platform linux/amd64 -f scripts/litert/Dockerfile -t domyn-forge-litert .
FROM ghcr.io/astral-sh/uv:python3.13-trixie

# Outside /work, so the mounted repository and its own .venv never shadow the image's environment.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /work

# The project itself is not installed: the conversion script and its tests do not import it. uv hardlinks the
# packages from its cache, on the same filesystem, and the cache is cleaned in the same layer, so the image holds one
# copy of the environment (about 5 GB).
RUN --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --locked --no-install-project --no-group torch-nightly --group litert \
    && uv cache clean

CMD ["bash"]
