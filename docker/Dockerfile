ARG BASE_IMAGE_TAG=v0.2.4
FROM slimerl/slime:${BASE_IMAGE_TAG}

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
RUN cd /root/slime/slime/backends/megatron_utils/kernels/int4_qat && pip install . --no-build-isolation
RUN pip install paramiko && \
    pip install --no-deps -e /root/slime/third_party/llm4cov_oss && \
    pip install 'tree-sitter>=0.25.2' 'tree-sitter-systemverilog>=0.3.1'
COPY . /opt/chorus
RUN pip install --no-deps --no-build-isolation -e /opt/chorus
WORKDIR /opt/chorus
ENTRYPOINT []
CMD ["/bin/bash"]
