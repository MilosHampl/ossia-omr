# syntax=docker/dockerfile:1.7
# ossia OMR cloud service (ADR-069, ADR-083). One Dockerfile, two EDITIONS chosen by a build argument, and two accelerators:
#
#   OMR_EDITION=commercial (default)  oemer 0.1.8 only (MIT). Safe to run for customers with no source offer. Slow (about 3 minutes and
#                                     6 GB a page) and weak on piano pages: see README.md (benchmark).
#   OMR_EDITION=agpl                  homr 0.7.0 + Audiveris 5.11.0 (both AGPL-3.0) and oemer. About 10 to 12 s and 1.2 GB a page.
#                                     Running this as a network service obliges the operator to offer ALL of this service's source
#                                     (including the wrapper in src/omr_server) to its users: read NOTICE.md and README.md first.
#                                     The owner decides; nothing builds the agpl edition by default.
#
#   commercial, CPU:  docker build -t omr-service:cpu .
#   agpl, CPU:        docker build -t omr-service:cpu-agpl --build-arg OMR_EDITION=agpl .
#   (run these from the folder that holds this Dockerfile: it is the build context and needs nothing outside it)
#   GPU (NVIDIA L4):  add --build-arg BASE=nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 --build-arg ORT_PKG=onnxruntime-gpu (not built or run yet)
# All weights are baked in, so a cold start downloads nothing.

ARG BASE=python:3.12-slim-bookworm
ARG OMR_EDITION=commercial

# ---- Audiveris from source with a JDK (agpl edition only); only the app dir ships ----------------------------------------
FROM eclipse-temurin:25-jdk-jammy AS audiveris-build-agpl
ARG AUDIVERIS_REF=5.11.0
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch ${AUDIVERIS_REF} https://github.com/Audiveris/audiveris.git /src
WORKDIR /src
RUN ./gradlew --no-daemon :app:installDist -x test
RUN set -e; d=$(find /src -maxdepth 5 -type d -path '*build/install/*' | grep -E '/install/[^/]+$' | head -1); echo "installDist: $d"; \
    mkdir -p /opt/audiveris && cp -r "$d"/. /opt/audiveris/ && ls /opt/audiveris/bin

# the commercial edition ships no Audiveris: an empty directory keeps the COPY below valid
FROM alpine:3.20 AS audiveris-build-commercial
RUN mkdir -p /opt/audiveris

FROM audiveris-build-${OMR_EDITION} AS audiveris

# ---- runtime ----------------------------------------------------------------------------------------------------------
FROM ${BASE} AS runtime
ARG ORT_PKG=onnxruntime
ARG OMR_EDITION
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 UV_PYTHON_INSTALL_DIR=/opt/python \
    OMR_HOME=/var/lib/omr OMR_AUDIVERIS_BIN=/opt/audiveris/bin/Audiveris OMR_EDITION=${OMR_EDITION} \
    PATH=/opt/venv/bin:/opt/java/bin:$PATH JAVA_HOME=/opt/java
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libgl1 libglib2.0-0 libgomp1 \
 && if [ "$OMR_EDITION" = "agpl" ]; then \
      apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng libgtk-3-0 \
      && ln -sf "$(ls /usr/lib/*/libgtk-3.so.0 | head -1)" "$(dirname "$(ls /usr/lib/*/libgtk-3.so.0 | head -1)")/libgtk-3.so"; \
    fi \
 && rm -rf /var/lib/apt/lists/*
# (Audiveris asks JNA for libgtk-3.so at start to read the HiDPI scale, headless or not: the symlink is required.)
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
COPY --from=eclipse-temurin:25-jre-jammy /opt/java/openjdk /opt/java
COPY --from=audiveris /opt/audiveris /opt/audiveris
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN case "$OMR_EDITION" in agpl) EXTRAS="oemer,homr,server" ;; commercial) EXTRAS="oemer,server" ;; *) echo "OMR_EDITION must be commercial or agpl" >&2; exit 1 ;; esac \
 && uv venv --python 3.12 /opt/venv \
 && uv pip install --python /opt/venv/bin/python ".[${EXTRAS}]" \
 && if [ "$ORT_PKG" = "onnxruntime-gpu" ]; then uv pip uninstall --python /opt/venv/bin/python onnxruntime && uv pip install --python /opt/venv/bin/python onnxruntime-gpu; fi \
 && rm -rf /root/.cache
# bake the weights (homr: `homr --init` in the agpl edition; oemer: its ONNX checkpoints) so nothing is fetched at run time
COPY docker/bake_weights.py /tmp/bake_weights.py
RUN python /tmp/bake_weights.py && rm /tmp/bake_weights.py
# licence texts and the source offer travel with the image in the agpl edition (AGPL-3.0 section 13: see NOTICE.md)
COPY SOURCE-OFFER.md LICENSE NOTICE.md /tmp/legal/
RUN if [ "$OMR_EDITION" = "agpl" ]; then mkdir -p /app/licences && cp /tmp/legal/* /app/licences/; fi; rm -rf /tmp/legal
RUN useradd -m -u 10001 omr && mkdir -p /var/lib/omr && chown -R omr /var/lib/omr
USER omr
EXPOSE 8080
# OMR_PERSONAL=1 lets `auto` use homr and Audiveris first: set only by the agpl edition
ENV PORT=8080 OMR_MAX_PAGES=10 OMR_MAX_BYTES=26214400 OMR_JOB_TIMEOUT_S=900 OMR_RESULT_TTL_S=600
CMD ["sh", "-c", "if [ \"$OMR_EDITION\" = agpl ]; then export OMR_PERSONAL=1; else export OMR_PERSONAL=0; fi; exec uvicorn omr_server.app:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 650"]
