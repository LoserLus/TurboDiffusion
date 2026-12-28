ARG BASE_IMAGE=42.228.13.241:5000/hcu/base_env/sglang:1.0.0-ubuntu22.04-dtk2610-py3.12-sf_b090-20261223-2203
ARG PV_IMAGE=turboh3-bw1000:sp8-dtk2610-py312-v2
FROM ${PV_IMAGE} AS reference
FROM ${BASE_IMAGE}
WORKDIR /opt/bw1000/pv
COPY --from=reference /job/pv-int8/libt6w800.so /job/pv-int8/libtail52.so /job/pv-int8/liby6vv2.so /job/pv-int8/liby6vv210.so ./
COPY pv.sha256 ./
RUN sha256sum -c pv.sha256 && which hipcc aicc ffmpeg torchrun
WORKDIR /workspace/TurboDiffusion
