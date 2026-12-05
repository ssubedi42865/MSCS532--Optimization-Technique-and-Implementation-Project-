"""Benchmark the layouts and write results/results.json.

Usage: python benchmark.py [--quick]
Each layout is built from the same data; the median of repeated timings
is reported, with the interquartile range.
"""
# PROGRAM FLOW
#   main() reads the command line, then runs three experiments:
#     A. run_layouts    - time and measure memory for each layout
#     B. run_locality   - sequential versus random access
#     C. run_conversion - cost of changing from one layout to another
#   Finally it saves all results to a JSON file.
import argparse
import gc
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

# Our builders and kernels from layouts.py.
import layouts as L

# Find the results folder relative to this file, so the script does not
# depend on which directory it is started from.
OUT = Path(__file__).resolve().parent.parent / "results"


def timed(fn, repeats):
    """Run fn repeatedly (after one warm-up); return (median_s, iqr_s, result)."""
    # Warm-up call: first-time costs are not counted.
    result = fn()
    # Collect one elapsed time per repetition.
    samples = []
    for _ in range(repeats):
        # Read a high-resolution clock before and after the call.
        t0 = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - t0)
    # Quartiles show how much the timings vary.
    q1, _, q3 = statistics.quantiles(samples, n=4)
    # The median is less affected by an occasional slow run than the mean.
    return statistics.median(samples), q3 - q1, result


def variants(data):
    """Yield (name, builder, kernel) triples."""
    # Hand back one (name, builder, kernel) set at a time.
    yield "Linked list (shuffled)", L.build_linked_list, L.ke_linked_list
    yield "Object list", L.build_object_list, L.ke_object_list
    yield "NumPy AoS", L.build_numpy_aos, L.ke_numpy
    yield "NumPy SoA", L.build_numpy_soa, L.ke_numpy
    # Allocate the in-place buffers once, outside the timed code.
    n = len(data)
    scratch, tmp = np.empty(n), np.empty(n)
    yield ("NumPy SoA in-place", L.build_numpy_soa,
           lambda s: L.ke_numpy_inplace(s, scratch, tmp))


def run_layouts(sizes, repeats):
    # Experiment A.
    rows = []
    # Repeat the whole comparison at each problem size.
    for n in sizes:
        # Make the input once, then compute a reference answer from it.
        data = L.make_data(n)
        expected = L.ke_numpy(L.build_numpy_soa(data))
        # Test the layouts one after another.
        for name, build, kernel in variants(data):
            # Clean up leftovers so they do not affect this measurement.
            gc.collect()
            # Trace memory only while building the layout, to see its size.
            tracemalloc.start()
            obj = build(data)
            mem = tracemalloc.get_traced_memory()[0]
            # Stop tracing before timing, because tracing slows the program.
            tracemalloc.stop()
            # Pause garbage collection so it cannot interrupt a timed run.
            gc.disable()
            # The lambda delays the call so timed() can run it repeatedly.
            med, iqr, result = timed(lambda: kernel(obj), repeats)
            # Turn garbage collection back on.
            gc.enable()
            # A fast answer is useless if it is wrong, so check it first.
            # Every layout must give the same answer (allowing rounding).
            assert abs(result - expected) <= 1e-9 * expected, (name, n)
            # Record this measurement.
            rows.append(dict(n=n, layout=name, seconds=med, iqr=iqr,
                             bytes_per_item=mem / n))
            print(f"n={n:>9,} {name:24s} {med*1e3:10.4f} ms "
                  f"{mem/n:7.1f} B/item", flush=True)
            # Free this layout before building the next one.
            del obj
    return rows


def run_locality(sizes, repeats):
    """Same NumPy work, same data, only the visiting order differs."""
    # Experiment B.
    rows = []
    rng = np.random.default_rng(1)
    for n in sizes:
        # One array of n numbers, used by both access orders.
        x = rng.random(n)
        # Two index lists with the same entries: in order, and shuffled.
        for name, idx in (("sequential", np.arange(n)),
                          ("random", rng.permutation(n))):
            # x[idx] fetches elements in the order given by idx, then sums them.
            med, iqr, _ = timed(lambda: x[idx].sum(), repeats)
            rows.append(dict(n=n, order=name, seconds=med, iqr=iqr))
            print(f"n={n:>9,} gather {name:10s} {med*1e3:10.4f} ms", flush=True)
    return rows


def run_conversion(n, repeats):
    """Cost of building SoA arrays for the 4 kernel fields from other layouts."""
    # Experiment C: prepare both possible starting layouts.
    data = L.make_data(n)
    objs, aos = L.build_object_list(data), L.build_numpy_aos(data)
    # Convert only the four fields the kernel reads.
    used = ("mass", "vx", "vy", "vz")
    # Objects to arrays: Python must visit every object for every field.
    from_objs = timed(lambda: {f: np.fromiter((getattr(p, f) for p in objs),
                                              float, n) for f in used}, repeats)[0]
    # AoS to SoA: NumPy copies each field in compiled code.
    from_aos = timed(lambda: {f: aos[f].copy() for f in used}, repeats)[0]
    print(f"n={n:,} convert objects->SoA {from_objs*1e3:.2f} ms, "
          f"AoS->SoA {from_aos*1e3:.2f} ms", flush=True)
    return dict(n=n, objects_to_soa=from_objs, aos_to_soa=from_aos)


def main():
    # Read the optional --quick flag.
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    quick = ap.parse_args().quick
    # Quick mode uses small sizes and few repeats, just to check it runs.
    sizes = [1_000, 10_000] if quick else [1_000, 10_000, 100_000, 1_000_000]
    gather = [1_000, 100_000] if quick else [10**3, 10**4, 10**5, 10**6, 10**7]
    repeats = 5 if quick else 15
    # Create the results folder if needed.
    OUT.mkdir(exist_ok=True)
    # Run the experiments. Versions and platform are saved with the numbers
    # so a reader knows what produced them.
    results = dict(
        python=sys.version.split()[0], numpy=np.__version__,
        machine=platform.platform(), repeats=repeats,
        layouts=run_layouts(sizes, repeats),
        locality=run_locality(gather, repeats),
        conversion=run_conversion(sizes[-1], repeats),
    )
    # Quick runs use a separate file so they never overwrite full results.
    target = OUT / ("results_quick.json" if quick else "results.json")
    target.write_text(json.dumps(results, indent=1))
    print("Saved", target)


# Run main() only when executed as a script, not when imported.
if __name__ == "__main__":
    main()
