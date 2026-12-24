# nayan in a container.
#
#   docker build -t nayan .                    # inspect-only, ~180 MB, has the 1.1 MB test model
#   docker build --build-arg WITH_DEEP=1 -t nayan:deep .   # + torch, real generation, ~2.4 GB
#
#   docker run -p 8080:8080 -e NAYAN_ALLOWED_HOSTS=localhost nayan
#
FROM python:3.12-slim

ARG WITH_DEEP=0
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NAYAN_HOME=/data

WORKDIR /app

# dependencies first, so a code change does not reinstall torch
COPY pyproject.toml README.md LICENSE MANIFEST.in ./
COPY nayan ./nayan
RUN pip install . && \
    if [ "$WITH_DEEP" = "1" ]; then \
      pip install torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install "transformers>=4.40" safetensors ; \
    fi

# a real, tiny model so the container is not an empty dashboard on first visit.
# 293K parameters, 1.1 MB, llama architecture: tokens, weights and memory all work.
RUN useradd -m -u 10001 nayan && \
    mkdir -p /home/nayan/models /data && \
    chown -R nayan /data
COPY tests/fixtures/stories260K.gguf /home/nayan/models/

USER nayan
EXPOSE 8080

# 0.0.0.0 is required in a container; NAYAN_ALLOWED_HOSTS must name the public
# hostname, or the Host guard answers 421 by design.
CMD ["nayan", "watch", "--host", "0.0.0.0", "--port", "8080", "--no-open"]
