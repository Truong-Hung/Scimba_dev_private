FROM ghcr.io/astral-sh/uv:python3.13-trixie

LABEL maintainer="Matthieu Boileau <matthieu.boileau@math.unistra.fr>"
LABEL description="Docker image for Scimba project dependencies."

# Install Pandoc, required by nbsphinx
RUN set -eux; \
    find /etc/apt -type f \( -name "*.sources" -o -name "*.list" \) \
    -exec sed -i 's|http://deb.debian.org|https://deb.debian.org|g' {} \;; \
    apt-get update && \
    apt-get install -y \
    pandoc git gmsh \
    # scimba-native (the compiled sparse direct, `native` and `native-gpu` CI
    # jobs): compiler, CMake, Ninja and OpenBLAS (CMake's FindBLAS needs
    # libopenblas-dev, without it the build stops at "Could NOT find BLAS")
    g++ cmake ninja-build libopenblas-dev \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Switch to scimba user
RUN useradd -ms /bin/bash scimba
USER scimba
WORKDIR /home/scimba

# Copy dependency files to install them in the Docker image
COPY --chown=scimba:scimba pyproject.toml uv.lock ./
# uv.lock lists scimba-native (the `native` extra) as a path dependency: uv
# reads its metadata even when the extra is not installed, so its pyproject
# must be there (the sources are not needed: the metadata is static).
COPY --chown=scimba:scimba native/scimba-native/pyproject.toml native/scimba-native/

# Sync dependencies (without installing the scimba project itself yet).
# --locked: fail if uv.lock does not match pyproject.toml, instead of silently
# re-resolving to the latest versions (which would build an image that does
# not match the lock the CI jobs then sync against).
# Only the groups the CI jobs sync: --all-groups would also pull the cuda13
# group and install two CUDA plugins for jax side by side.
RUN uv sync --locked --no-install-project --group ci --group lint --group doc

# Set up environment for uv
ENV VIRTUAL_ENV="/home/scimba/.venv"
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
