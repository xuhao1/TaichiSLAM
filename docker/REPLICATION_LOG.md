---
venue: IROS
year: 2022
repo: xuhao1__TaichiSLAM
url: https://github.com/xuhao1/TaichiSLAM
commit: 5d616cb
paper: Fast 3D Sparse Topological Skeleton Graph Generation for Mobile Robot Global Planning
languages: Python (Taichi-Lang)
ros: none (optional ROS 1 node not containerized)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_topo_demo.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: bundled (data/ri_tsdf.npy, data/ri_new_tsdf.npy TSDF maps, 50 MB)
demo: headless tests/gen_topo_graph.py - node-expansion benchmark + topological skeleton graph generation on the bundled ri_tsdf map (Taichi CPU, 3 threads), graph saved as npy + top-down PNG
run_command: docker build -t osrr/xuhao1__taichislam:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/xuhao1__taichislam:demo
result: partial
result_detail: "ri_tsdf map: 690 nodes, 2378 edges (median 1.22 m, max 2.53 m), 78270 facelets, generated in 6.7 s on CPU, node expansion 11.5 ms; ri_new_tsdf: 401 nodes, 1398 edges, 4.2 s; [demo] RESULT: PASS. Paper's C++/PCL implementation and its maze/machine-hall benchmarks (Table III) are not in the repo"
fixes: own map loader (bundled maps use key voxel_size, DenseTSDF.loadMap reads voxel_scale -> KeyError); neighbor_node_ids buffer enlarged 64 -> 4096 (upstream overflow corrupted memory, 340 spurious edges up to 39 m); libx11/libgl runtime libs for taichi_core; headless script instead of the GGUI render loop; taichi 1.4.1 and numpy<2 pinned
image_size: 824 MB
build_minutes: 3
work_minutes: 50
date: "2026-12-16"
---

## Summary

TaichiSLAM is a Taichi-Lang dense-mapping library; its `TopoGraphGen` class is the repo's implementation of the
paper's skeleton-graph algorithm (ray sampling around a node, convex hull of the black rays as polyhedron, frontier
facelets clustered into frontiers, FIFO frontier expansion, connections to neighbouring polyhedra) on a TSDF map.
A CPU-only Docker image runs a headless version of the upstream `tests/gen_topo_graph.py` on the bundled indoor
TSDF map and produces a clean skeleton graph (690 nodes, 2378 edges) in ~6.7 s. Two upstream bugs had to be
worked around in the demo script (map-key mismatch, buffer overflow giving spurious long edges). Marked `partial`
because the paper's numbers come from a separate C++/PCL point-cloud implementation on maze / machine-hall / hall
maps that are not in the repo, so Table III cannot be reproduced; only the Taichi port is exercised.

## Repository

- Python package `taichi_slam` (mapping: Octomap, TSDF, ESDF, submaps, marching cubes, `topo_graph.py`), ROS 1 node
  `scripts/taichislam_node.py` + launch files for RealSense/L515 bags (Dropbox bag, not used), tests/demos in
  `tests/`, two bundled TSDF maps in `data/`. requirements: numpy scipy matplotlib taichi transformations (unpinned).
- No Dockerfile upstream. Last commit 5d616cb "Fix skeleton gen" (2023-01-13).
- Paper (arXiv 2208.04248) Sec. V-A: "Our implementation ... uses point cloud as an input map ... nearest neighbor
  search provided by PCL ... quickhull", i7-4770K CPU. That C++ code is not in this repository.

## Steps

1. Read README / `tests/gen_topo_graph.py`: the demo opens a Taichi GGUI window (`ti.ui.Window`, needs a display and
   Vulkan) and loops forever, so wrote `docker/run_topo_demo.py`, which does the same computation headless
   (benchmark + `generate_topo_graph` twice, second run timed) and saves nodes/edges/facelets + a matplotlib PNG.
2. `Dockerfile` on `python:3.10-slim-bookworm` with taichi 1.4.1 (Jan 2023 era), numpy<2 (pickled maps),
   scipy<1.12, matplotlib<3.8, transformations. Build was pip-only (no compilation; `--cpus=3` on every run,
   no make jobs needed). Taichi run with `arch=cpu`, `cpu_max_num_threads=3`; `-e NVIDIA_VISIBLE_DEVICES=void`.
3. First run: `ImportError: libX11.so.6` from `taichi._lib.core` -> added `libx11-6 libgl1 libegl1 libglib2.0-0`.
4. `KeyError: 'voxel_scale'` in `DenseTSDF.loadMap`: the bundled maps store `voxel_size`. Demo uses its own loader
   (same constructor + `load_numpy` calls, accepts either key).
5. First successful run: 690 nodes, 2764 edges, but the top-down plot showed hundreds of edges crossing the whole
   building (351 edges > 4 m, max 39 m). Diagnosis: `neighbor_node_ids` has `coll_det_num` = 64 entries, but
   `add_mesh` -> `detect_facelet_frontier` appends one id per facelet whose ray hits another polyhedron (up to 124
   facelets per hull); the unchecked out-of-bounds writes corrupt adjacent Taichi memory (even
   `neighbor_node_num` read back as 661). Enlarging the field to 4096 entries (from the demo script, before kernel
   compilation) gives max 86 neighbours, 2378 edges and no edge longer than 2.53 m; the plot is a clean skeleton
   following the corridors and rooms. `--no_neighbor_fix` reproduces the upstream behaviour (340 edges > 6 m -> FAIL).
6. Added a sanity check to the PASS criterion (no edge longer than 4 x ray distance), non-root `USER slam`
   (tested, writes to a mounted `OUTPUT_DIR`), pyflakes clean.

## Result

```
[Taichi] version 1.4.1, llvm 15.0.4, commit e67c674e, linux, python 3.10.22
[Taichi] Starting on arch=x64
TSDF map initialized blocks 64x64x7
[demo] loaded 1800300 TSDF voxels from /TaichiSLAM/data/ri_tsdf.npy
[demo] map ri_tsdf.npy: voxel 0.1 m, 155563 TSDF surface voxels; start point [1.0, 0.0, 1.0]
avg detect_collisions time 0.233ms
avg gen convex cost time 11.270ms
[demo] avg node expansion time: 11.51 ms (100 runs)
[demo] first run (incl. JIT) 8089 ms
[demo] skeleton graph: 690 nodes, 2378 edges, 78270 facelets, 16272 frontiers, generation time 6663 ms
[demo] wrote nodes.npy, edges.npy, facelets.npy, skeleton_topdown.png to /out
[demo] edge length median 1.22 m, max 2.53 m, 0 edges longer than 6.0 m
[demo] RESULT: PASS (690 nodes, 2378 edges, 6663 ms, node expansion 11.51 ms)
```

Second map (`--map data/ri_new_tsdf.npy`): 401 nodes, 1398 edges, 4.2 s, node expansion 4.8 ms, PASS.
Whole container run ~24 s with 3 CPUs. For scale, the paper reports 2.9 s for a 438-vertex graph of a multi-floor
hall and 0.65 s for 162 vertices with its C++ implementation (different maps, so not comparable).

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/xuhao1__TaichiSLAM.git
cd xuhao1__TaichiSLAM
docker build -t taichislam .
docker run --rm --cpus=3 taichislam                                    # prints [demo] RESULT: PASS
mkdir -p out && chmod 777 out
docker run --rm --cpus=3 -e OUTPUT_DIR=/out -v "$PWD/out:/out" taichislam   # keeps nodes/edges/PNG
docker run --rm --cpus=3 taichislam python3 docker/run_topo_demo.py --map data/ri_new_tsdf.npy
docker run --rm --cpus=3 taichislam python3 docker/run_topo_demo.py --no_neighbor_fix   # upstream bug -> FAIL
```

## Limitations / notes

- Only the Taichi TSDF port of the algorithm is replicated; the paper's C++/PCL implementation, its maze and
  machine-hall benchmarks, the comparisons with [1]/[2] and the A* planning results are not available here.
- CPU only (host GPU containers unavailable); Taichi's CUDA backend (`TAICHI_ARCH=cuda`, `--gpus all`) untested.
- The interactive GGUI viewer, the ROS 1 node (needs the Dropbox RealSense bag) and ESDF/octomap demos not run.
- Upstream bug worth reporting: `neighbor_node_ids = ti.field(ti.i32, shape=coll_det_num)` in
  `topo_graph.py` overflows; `loadMap` key `voxel_scale` vs. `voxel_size` in the bundled maps.

## Reviewer note (2026-12-16)
Partial confirmed. The repo contains only a Taichi re-implementation that works on TSDF maps. The paper's C++/PCL implementation and its benchmarks (Table III maps, timings, comparisons, A* results) are not in the repo, so no paper numbers could be compared. Our headless demo builds a plausible skeleton graph on both bundled maps, but only after two workarounds for upstream bugs, both applied in our own script:
- `DenseTSDF.loadMap` reads `voxel_scale`, while the bundled maps store `voxel_size`;
- `neighbor_node_ids` in topo_graph.py overflows its 64-entry buffer, which produces false edges up to 39 m long.
