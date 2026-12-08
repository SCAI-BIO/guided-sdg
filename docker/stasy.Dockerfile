FROM continuumio/miniconda3:latest

LABEL org.opencontainers.image.source="https://github.com/SCAI-BIO/guided-sdg"

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        git patchelf ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/STaSy

RUN git clone https://github.com/JayoungKim408/STaSy.git .

RUN conda env create -f requirement.yaml && \
    conda clean --all -y

# Compatibility fixes
RUN patchelf --clear-execstack \
    /opt/conda/envs/stasy/lib/python3.10/site-packages/torch/lib/libtorch_cpu.so

# Support CPU-only execution and correct evaluation indexing
RUN sed -i \
    's/torch\.cuda\.device_count()/max(1, torch.cuda.device_count())/g' \
    /opt/STaSy/datasets.py && \
    sed -i \
    's/scores\.mean(axis=0)\[metric\]/scores[metric]/g' \
    /opt/STaSy/run_lib.py

RUN conda run --no-capture-output -n stasy \
    python -c "import torch, numpy; print(torch.__version__)"

ENTRYPOINT ["/opt/conda/envs/stasy/bin/python", "main.py"]