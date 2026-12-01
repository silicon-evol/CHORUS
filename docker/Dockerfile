ARG BASE_IMAGE=slimerl/slime@sha256:ffdd54cdcd122412fec46aca6659a577da9d4f950bcf36ffc1d5b734231c8dea
FROM python@sha256:80f5d259a5969c86f6c92145d572de4a68c68e0edd28d4367dec0fb411b42af3 AS cpu-check
WORKDIR /opt/chorus
RUN pip install 'setuptools==75.8.0' 'wheel==0.45.1'
COPY . .
RUN pip install --no-deps --no-build-isolation -e .
RUN python scripts/check_layout.py && python -m unittest discover -s tests -v
ENTRYPOINT []
CMD ["python", "-m", "chorus", "mock-eda"]

FROM ${BASE_IMAGE} AS runtime
ARG TORCH_CUDA_ARCH_LIST=9.0
ARG MAX_JOBS=2

RUN rm -rf /root/slime
COPY third_party/slime /root/slime
# Replace the source-layout sibling symlink with the explicitly pinned tree.
RUN rm /root/slime/third_party/llm4cov_oss
COPY third_party/llm4cov /root/slime/third_party/llm4cov_oss
RUN cd /sgl-workspace/sglang && \
    git apply -p1 /root/slime/docker/patch/llm4cov/opd_topk_token_ids_sglang.patch && \
    git apply -p1 /root/slime/docker/patch/llm4cov/opd_topk_ids_only_sglang.patch
RUN test -f /root/slime/third_party/llm4cov_oss/src/llm4cov/eda_client/xfer_client.py
RUN cd /root/slime && pip install --no-deps --no-build-isolation -e .
RUN cd /root/slime/slime/backends/megatron_utils/kernels/int4_qat && \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" MAX_JOBS="${MAX_JOBS}" pip install . --no-build-isolation
RUN pip install paramiko && \
    pip install --no-deps -e /root/slime/third_party/llm4cov_oss && \
    pip install 'tree-sitter>=0.25.2' 'tree-sitter-systemverilog>=0.3.1'
COPY . /opt/chorus
RUN pip install --no-deps --no-build-isolation -e /opt/chorus
WORKDIR /opt/chorus
ENTRYPOINT []
CMD ["/bin/bash"]
