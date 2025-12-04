FROM ghcr.io/astral-sh/uv:latest as uv-builder
FROM nvcr.io/nvidia/pytorch:25.08-py3
# 24.07-py3
LABEL authors="Yihao Wang"

#
# Goal:
# - Use uv to install all project dependencies (from pyproject.toml / uv.lock)
#   into a global venv that becomes the default Python for the container.
# - Do NOT copy project code; bind-mount source under /pycode at runtime
#   (e.g., -v /host/path:/pycode/DLTransformer) for fast iteration.
#

# Work in a minimal, non-project path just for dependency resolution
WORKDIR /opt/app
COPY --from=uv-builder /uv /uvx /bin/

# Copy only dependency definitions (no source code)
COPY pyproject.toml uv.lock* /opt/app/

# Install uv and create a global venv with all deps
# - UV_PROJECT_ENVIRONMENT points uv to create/use /opt/venv
# - Use --frozen to respect uv.lock, and --no-dev for runtime image
# - Set VIRTUAL_ENV and prepend bin to PATH so this venv is the default Python
ENV UV_PROJECT_ENVIRONMENT="/opt/venv" \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_REFERENCE=only-system


RUN uv --version \
    && if uv sync --frozen --extra nvfuse --no-dev --no-install-project; then \
         echo "uv sync succeeded in frozen mode"; \
       else \
         echo "uv sync --frozen failed; falling back to non-frozen" >&2; \
         uv sync --no-dev --no-install-project; \
       fi

# Make the uv-managed venv the default Python for the whole container
ENV VIRTUAL_ENV="/opt/venv"
ENV PATH="${VIRTUAL_ENV}/bin:/root/.local/bin:${PATH}"

# Create /pycode for bind-mounted source and add to import path
# The project uses a src/ layout, so include /pycode/src for imports.
RUN mkdir -p /pycode
ENV PYTHONPATH="/pycode/src${PYTHONPATH:+:$PYTHONPATH}"

# Default working directory (can be anywhere; /workspace is common for notebooks)
WORKDIR /workspace
