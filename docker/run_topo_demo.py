#!/usr/bin/env python3
"""Headless version of tests/gen_topo_graph.py (topological skeleton graph from a TSDF map).

Loads the bundled TSDF map (data/ri_tsdf.npy), runs the node-expansion benchmark and the full
skeleton-graph generation of Chen et al., "Fast 3D Sparse Topological Skeleton Graph Generation
for Mobile Robot Global Planning" (IROS 2022), then writes the graph (nodes, edges, polyhedron
facelets) as .npy files plus a top-down PNG plot instead of opening the Taichi GGUI window.

Environment variables:
  TAICHI_ARCH        cpu (default) or cuda / gpu
  TAICHI_THREADS     CPU threads for Taichi (default 3)
  OUTPUT_DIR         where results are written (default: a fresh tempfile directory)
"""
import argparse
import os
import sys
import tempfile
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

import taichi as ti  # noqa: E402


def load_map(dense_tsdf_cls, filename):
    """DenseTSDF.loadMap() with a fallback for the key name used in the bundled maps.

    The bundled data/*.npy files store the voxel size as 'voxel_size', while
    DenseTSDF.loadMap() (commit 5d616cb) reads 'voxel_scale' and raises KeyError.
    """
    obj = np.load(filename, allow_pickle=True).item()
    voxel_scale = obj["voxel_scale"] if "voxel_scale" in obj else obj["voxel_size"]
    mapping = dense_tsdf_cls(map_scale=obj["map_scale"], voxel_scale=voxel_scale,
                             texture_enabled=obj["texture_enabled"],
                             num_voxel_per_blk_axis=obj["num_voxel_per_blk_axis"],
                             is_global_map=True)
    mapping.load_numpy(0, obj["indices"], obj["TSDF"], obj["W_TSDF"], obj["occupy"], obj["color"])
    print(f"[demo] loaded {obj['TSDF'].shape[0]} TSDF voxels from {filename}")
    return mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map", default=os.path.join(REPO, "data", "ri_tsdf.npy"))
    parser.add_argument("--start_pt", default="1.0, 0, 1.0")
    parser.add_argument("--ray", type=float, default=1.5, help="max raycast distance")
    parser.add_argument("--coll_det_num", type=int, default=64, help="collision detection rays")
    parser.add_argument("--run_num", type=int, default=100, help="benchmark repetitions")
    parser.add_argument("--no_neighbor_fix", action="store_true",
                        help="keep the upstream 64-entry neighbor_node_ids buffer (overflows, see docker/REPLICATION_LOG.md)")
    parser.add_argument("--min_nodes", type=int, default=10, help="PASS threshold on graph nodes")
    args = parser.parse_args()

    np.random.seed(1)
    start_pt = np.array([float(x) for x in args.start_pt.split(",")])
    arch_name = os.environ.get("TAICHI_ARCH", "cpu")
    arch = {"cpu": ti.cpu, "cuda": ti.cuda, "gpu": ti.gpu}[arch_name]
    init_kwargs = {"arch": arch, "offline_cache": False, "device_memory_fraction": 0.5}
    if arch_name == "cpu":
        init_kwargs["cpu_max_num_threads"] = int(os.environ.get("TAICHI_THREADS", "3"))
    ti.init(**init_kwargs)

    # Imported after ti.init(): the module creates Taichi types at import time.
    from taichi_slam.mapping import DenseTSDF, TopoGraphGen

    out_dir = os.environ.get("OUTPUT_DIR") or tempfile.mkdtemp(prefix="topo_demo_")
    os.makedirs(out_dir, exist_ok=True)

    densemap = load_map(DenseTSDF, args.map)
    densemap.disp_floor = -1
    densemap.cvt_TSDF_surface_to_voxels()
    n_surf = int(densemap.num_TSDF_particles[None])
    print(f"[demo] map {os.path.basename(args.map)}: voxel {densemap.voxel_scale} m, "
          f"{n_surf} TSDF surface voxels; start point {start_pt.tolist()}")

    # Node-expansion benchmark (same as tests/gen_topo_graph.py --benchmark)
    bench = TopoGraphGen(densemap, max_raycast_dist=1.5)
    bench.test_detect_collisions(start_pt)
    bench.node_expansion(start_pt, False)
    s = time.time()
    bench.node_expansion_benchmark(start_pt, False, run_num=args.run_num)
    dt_exp = (time.time() - s) * 1000 / args.run_num
    print(f"[demo] avg node expansion time: {dt_exp:.2f} ms ({args.run_num} runs)")

    topo = TopoGraphGen(densemap, max_raycast_dist=args.ray, coll_det_num=args.coll_det_num,
                        frontier_combine_angle_threshold=20)
    if not args.no_neighbor_fix:
        # Upstream sizes neighbor_node_ids with coll_det_num (64), but add_mesh() appends one entry
        # per facelet whose frontier ray hits another polyhedron (a convex hull of 64 rays has up
        # to 124 facelets). The unchecked overflow corrupts neighbouring Taichi memory and produces
        # spurious edges tens of metres long. Enlarge the buffer before the kernels are compiled.
        topo.neighbor_node_ids = ti.field(ti.i32, shape=max(4096, 4 * args.coll_det_num))
    s = time.time()
    topo.generate_topo_graph(start_pt, max_nodes=100000)  # first call includes JIT compilation
    t_first = (time.time() - s) * 1000
    topo.reset()
    s = time.time()
    num_nodes = topo.generate_topo_graph(start_pt, max_nodes=100000)
    t_gen = (time.time() - s) * 1000
    num_edges = int(topo.edge_num[None]) // 2
    num_facelets = int(topo.num_facelets[None])
    num_frontiers = int(topo.num_frontiers[None])
    print(f"[demo] first run (incl. JIT) {t_first:.0f} ms")
    print(f"[demo] skeleton graph: {num_nodes} nodes, {num_edges} edges, {num_facelets} facelets, "
          f"{num_frontiers} frontiers, generation time {t_gen:.0f} ms")

    nodes = topo.nodes.center.to_numpy()[:num_nodes]
    edges = topo.edges.to_numpy()[: 2 * num_edges].reshape(-1, 2, 3)
    np.save(os.path.join(out_dir, "nodes.npy"), nodes)
    np.save(os.path.join(out_dir, "edges.npy"), edges)
    np.save(os.path.join(out_dir, "facelets.npy"),
            topo.tri_vertices.to_numpy()[: 3 * num_facelets].reshape(-1, 3, 3))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surf = densemap.export_TSDF_xyz.to_numpy()[:n_surf]
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(surf[:, 0], surf[:, 1], s=0.2, c="0.7")
    for a, b in edges:
        ax.plot([a[0], b[0]], [a[1], b[1]], "b-", lw=0.8)
    ax.scatter(nodes[:, 0], nodes[:, 1], s=8, c="r", zorder=3)
    ax.scatter([start_pt[0]], [start_pt[1]], s=60, c="g", marker="*", zorder=4)
    ax.set_aspect("equal")
    ax.set_title(f"Topological skeleton graph: {num_nodes} nodes, {num_edges} edges")
    fig.savefig(os.path.join(out_dir, "skeleton_topdown.png"), dpi=120)
    print(f"[demo] wrote nodes.npy, edges.npy, facelets.npy, skeleton_topdown.png to {out_dir}")

    lengths = np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)
    # Two adjacent polyhedra have centres within ~2 * max raycast distance of each other.
    max_len = 4.0 * args.ray
    n_long = int((lengths > max_len).sum())
    print(f"[demo] edge length median {np.median(lengths):.2f} m, max {lengths.max():.2f} m, "
          f"{n_long} edges longer than {max_len:.1f} m")
    finite = bool(np.isfinite(nodes).all() and np.isfinite(edges).all())
    ok = num_nodes >= args.min_nodes and num_edges > 0 and finite and n_long == 0
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'} ({num_nodes} nodes, {num_edges} edges, "
          f"{t_gen:.0f} ms, node expansion {dt_exp:.2f} ms)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
