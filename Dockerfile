# TaichiSLAM (Taichi-Lang dense mapping backend) with the topological skeleton graph generator of
# Chen et al., "Fast 3D Sparse Topological Skeleton Graph Generation for Mobile Robot Global
# Planning" (IROS 2022). Headless, CPU by default (Taichi's LLVM CPU backend); no ROS.
#
# Build:   docker build -t taichislam .
#
# Run the skeleton-graph demo on the bundled TSDF map (data/ri_tsdf.npy); prints
# "[demo] RESULT: PASS|FAIL" and writes nodes/edges/facelets .npy + a top-down PNG:
#          docker run --rm --cpus=3 taichislam
#          docker run --rm --cpus=3 -e OUTPUT_DIR=/out -v "$PWD/out:/out" taichislam
#          docker run --rm --cpus=3 taichislam python3 docker/run_topo_demo.py --map data/ri_new_tsdf.npy
#
# Environment: TAICHI_ARCH=cpu|cuda (default cpu; cuda needs --gpus all), TAICHI_THREADS (default 3),
# OUTPUT_DIR (default: a fresh tempfile directory inside the container).
# The upstream interactive viewer (tests/gen_topo_graph.py) needs a display and Vulkan (Taichi GGUI).

FROM python:3.10-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    TAICHI_ARCH=cpu \
    TAICHI_THREADS=3

# libtaichi_python.so links against X11/GL even when no window is opened.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libx11-6 libgl1 libegl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Versions of the repo's era (last commit Jan 2023): Taichi 1.4.x, NumPy 1.x (the bundled maps
# are pickled NumPy dicts).
RUN python3 -m pip install \
        "taichi==1.4.1" "numpy<2" "scipy<1.12" "matplotlib<3.8" transformations

COPY . /TaichiSLAM
WORKDIR /TaichiSLAM

RUN useradd -m -u 1000 slam
USER slam

CMD ["python3", "docker/run_topo_demo.py"]
