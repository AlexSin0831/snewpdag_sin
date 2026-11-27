#!/usr/bin/env python3
"""Merge completed Poisson MC jobs without executing their plotting scripts.

Example:
    python snewpdag/data/merge_poisson_mc.py output/poisson_config_mc_toy/cluster_123 \
        --output output/poisson_config_mc_toy/summary_123 \
        --expected-jobs 200 --expected-trials 1000

Pass a single job archive or a directory containing mc_results.npz files. The
combined archive preserves the raw probability sum and also supplies a
probability map normalized to sum to 1.
Readable CSV tables and JSON metadata are written alongside the NPZ archive.
True-direction CL values use the Chi2CL survival-probability convention: the
confidence region at level alpha contains the truth when CL >= 1 - alpha.
"""

import argparse
import ast
import csv
import io
import json
import math
from pathlib import Path
import struct
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np


HISTOGRAMS = tuple(
    f"{kind}{pair}" for kind in ("rawpull", "normalisedpull") for pair in (1, 2, 3)
)
HIST_SCALARS = ("count", "underflow", "overflow", "sum", "sum2", "sum3")
SETTINGS = ("schema_version", "config_sha256", "analysis", "nside", "ordering",
            "frame", "true_ra_deg", "true_dec_deg", "pull_histograms")


def _load_array(raw, name):
    """Read an array, including legacy x86 Linux long-double moment scalars.

    Older MCOutput files preserved Hist1D moments as padded x87 80-bit values
    with the platform-specific '<f16' descriptor. Apple Silicon NumPy cannot
    construct that dtype. Decode only these known scalar fields as float64;
    the archive itself stays unchanged. New exports use float64 throughout.
    """
    stream = io.BytesIO(raw)
    try:
        return np.load(stream, allow_pickle=False)
    except ValueError as error:
        stream.seek(0)
        version = np.lib.format.read_magic(stream)
        if version not in ((1, 0), (2, 0), (3, 0)):
            raise error
        length_size = 2 if version == (1, 0) else 4
        length_bytes = stream.read(length_size)
        if len(length_bytes) != length_size:
            raise error
        length = int.from_bytes(length_bytes, 'little')
        if length > 10000:
            raise error
        header = ast.literal_eval(stream.read(length).decode('utf8' if version == (3, 0) else 'latin1'))
        if not isinstance(header, dict):
            raise error
        legacy_fields = {f'{prefix}_{suffix}' for prefix in HISTOGRAMS
                         for suffix in ('sum', 'sum2', 'sum3')}
        if (name not in legacy_fields or header.get('descr') != '<f16'
                or header.get('shape') != ()):
            raise error
        payload = stream.read()
        if len(payload) != 16:
            raise ValueError(f'{name}: invalid legacy long-double scalar size') from error
        significand, sign_exponent = struct.unpack('<QH', payload[:10])
        exponent = sign_exponent & 0x7fff
        integer_bit = significand >> 63
        if exponent == 0x7fff or (exponent != 0 and integer_bit != 1):
            raise ValueError(f'{name}: unsupported or non-finite x87 long-double value') from error
        try:
            value = math.ldexp(float(significand), (exponent or 1) - 16383 - 63)
        except OverflowError as overflow:
            raise ValueError(f'{name}: long-double value exceeds float64 range') from overflow
        if sign_exponent & 0x8000:
            value = -value
        return np.array(value, dtype=np.float64)


def discover_jobs(source):
    """Use an explicit archive or discover only per-job archives under a folder."""
    directory = Path(source)
    if directory.is_file():
        return [directory]
    if not directory.is_dir():
        raise ValueError(f"Input directory does not exist: {directory}")
    paths = sorted(directory.rglob("mc_results.npz"))
    if not paths:
        raise ValueError(f"No mc_results.npz files found under {directory}")
    return paths


def _integer(value, name, minimum=0):
    if type(value) is not int or not minimum <= value <= np.iinfo(np.int64).max:
        raise ValueError(f"{name} must be an integer >= {minimum} fitting int64")
    return value


def _numeric(arrays, name, shape=None, finite=True, nonnegative=False):
    if name not in arrays:
        raise ValueError(f"Missing array: {name}")
    value = arrays[name]
    if value.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    if shape is not None and value.shape != shape:
        raise ValueError(f"{name}: expected shape {shape}, found {value.shape}")
    if finite and not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains non-finite values")
    if nonnegative and np.any(value < 0):
        raise ValueError(f"{name} contains negative values")
    return value


def _pull_prefixes(metadata):
    enabled = metadata.get("pull_histograms", True)
    if type(enabled) is not bool:
        raise ValueError("pull_histograms must be a boolean")
    return HISTOGRAMS if enabled else ()


def load_job(path):
    """Read one completed job and validate its accounting and data shapes."""
    try:
        with ZipFile(path) as archive:
            arrays = {name[:-4]: _load_array(archive.read(name), name[:-4])
                      for name in archive.namelist() if name.endswith('.npy')}
        raw_metadata = arrays.get("metadata")
        if raw_metadata is None or raw_metadata.shape != () or raw_metadata.dtype.kind != "U":
            raise ValueError("metadata must be a scalar JSON string")
        metadata = json.loads(raw_metadata.item())
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        metadata.setdefault("pull_histograms", True)
        prefixes = _pull_prefixes(metadata)
        for key in (*SETTINGS, "run_tag", "seed", "requested_trials", "successful_trials"):
            if key not in metadata:
                raise ValueError(f"Missing metadata: {key}")
        if metadata["schema_version"] != 1:
            raise ValueError("Unsupported schema_version; expected 1")
        if not isinstance(metadata["run_tag"], str) or not metadata["run_tag"]:
            raise ValueError("run_tag must be a nonempty string")
        _integer(metadata["seed"], "seed")
        requested = _integer(metadata["requested_trials"], "requested_trials", 1)
        successful = _integer(metadata["successful_trials"], "successful_trials")
        if successful > requested:
            raise ValueError("successful_trials exceeds requested_trials")
        digest = metadata["config_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("config_sha256 must be a SHA-256 hex digest")
        if not isinstance(metadata["analysis"], dict):
            raise ValueError("analysis metadata must be a dictionary of physical settings")
        nside = _integer(metadata["nside"], "nside", 1)
        if nside & (nside - 1):
            raise ValueError("NESTED nside must be a power of two")
        if metadata["ordering"] != "NESTED" or metadata["frame"] != "icrs":
            raise ValueError("Expected NESTED pixel ordering and icrs coordinates")
        for key in ("true_ra_deg", "true_dec_deg"):
            if type(metadata[key]) not in (int, float) or not np.isfinite(metadata[key]):
                raise ValueError(f"{key} must be a finite number")
        if not -90 <= metadata["true_dec_deg"] <= 90:
            raise ValueError("true_dec_deg must be between -90 and 90")

        for name in ("probability_sum", "best_pixel_counts"):
            values = _numeric(arrays, name, (12 * nside * nside,), nonnegative=True)
            if not np.isclose(values.sum(), successful, rtol=1e-7, atol=1e-9):
                raise ValueError(f"{name} total does not equal successful_trials")
        trial_ids = _numeric(arrays, "trial_id", (requested,))
        if trial_ids.dtype.kind not in "iu" or not np.array_equal(trial_ids, np.arange(requested)):
            raise ValueError("trial_id must enumerate every requested trial from zero")
        cl = _numeric(arrays, "true_cl", (requested,), finite=False)
        valid = np.isfinite(cl)
        if np.any(np.isinf(cl)) or np.any((cl[valid] < 0) | (cl[valid] > 1)):
            raise ValueError("true_cl must be between 0 and 1, or NaN for failed trials")
        if int(valid.sum()) != successful:
            raise ValueError("Finite true_cl count does not equal successful_trials")

        for prefix in prefixes:
            bins = _numeric(arrays, f"{prefix}_bins", nonnegative=True)
            if bins.ndim != 1 or bins.size == 0:
                raise ValueError(f"{prefix}_bins must be a nonempty vector")
            edges = _numeric(arrays, f"{prefix}_edges", (bins.size + 1,))
            if np.any(np.diff(edges) <= 0):
                raise ValueError(f"{prefix}_edges must be strictly increasing")
            for suffix in HIST_SCALARS:
                _numeric(arrays, f"{prefix}_{suffix}", (),
                         nonnegative=suffix in ("count", "underflow", "overflow", "sum2"))
            count = float(arrays[f"{prefix}_count"])
            if count > requested or count != int(count):
                raise ValueError(f"{prefix}_count must be an integer <= requested_trials")
            if bins.sum() > count or any(float(arrays[f"{prefix}_{s}"]) > count for s in ("underflow", "overflow")):
                raise ValueError(f"{prefix} bin/flow counts exceed its entry count")
            # Hist1D counts the exact upper edge both in the last bin and in
            # overflow, so bins + underflow + overflow is not required to equal count.
        return metadata, arrays
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, BadZipFile, EOFError) as error:
        raise ValueError(f"{path}: {error}") from error


def merge_jobs(paths, expected_jobs=None, expected_trials=None):
    """Sum maps/histograms and concatenate trial values, keeping failed trials."""
    paths = list(paths)
    if not paths:
        raise ValueError("No job files to merge")
    if expected_jobs is not None and len(paths) != expected_jobs:
        raise ValueError(f"Expected {expected_jobs} jobs, found {len(paths)}")
    merged, jobs, trial_ids, trial_seeds, cls = {}, [], [], [], []
    seen_seeds = set()
    for path in paths:
        metadata, arrays = load_job(path)
        prefixes = _pull_prefixes(metadata)
        if metadata["seed"] in seen_seeds:
            raise ValueError(f"Duplicate initial seed {metadata['seed']}: {path}; reruns reuse the same RNG stream")
        seen_seeds.add(metadata["seed"])
        if jobs:
            for key in SETTINGS:
                if metadata[key] != jobs[0][key]:
                    raise ValueError(f"Incompatible metadata {key}: {path}")
            for prefix in prefixes:
                name = f"{prefix}_edges"
                if not np.array_equal(arrays[name], merged[name]):
                    raise ValueError(f"Incompatible histogram edges {prefix}: {path}")
        else:
            for prefix in prefixes:
                name = f"{prefix}_edges"
                merged[name] = arrays[name].copy()
        for name in ("probability_sum", "best_pixel_counts", *(
            f"{prefix}_{suffix}" for prefix in prefixes for suffix in ("bins", *HIST_SCALARS)
        )):
            if name not in merged:
                merged[name] = np.array(arrays[name], dtype=float, copy=True)
            else:
                merged[name] += arrays[name]
        trial_ids.append(arrays["trial_id"])
        trial_seeds.append(np.full(metadata["requested_trials"], metadata["seed"], dtype=np.int64))
        cls.append(arrays["true_cl"])
        jobs.append(metadata)

    requested = sum(job["requested_trials"] for job in jobs)
    successful = sum(job["successful_trials"] for job in jobs)
    if expected_trials is not None and requested != expected_trials:
        raise ValueError(f"Expected {expected_trials} requested trials, found {requested}")
    if not successful:
        raise ValueError("No successful pointing trials; cannot normalize a probability map")
    merged["probability"] = merged["probability_sum"] / merged["probability_sum"].sum()
    merged["trial_id"] = np.concatenate(trial_ids)
    merged["seed"] = np.concatenate(trial_seeds)
    merged["true_cl"] = np.concatenate(cls)
    finite_cl = merged["true_cl"][np.isfinite(merged["true_cl"])]
    levels = (0.6827, 0.90, 0.95)
    summary = {
        "job_count": len(jobs), "requested_trials": requested,
        "successful_trials": successful, "failed_trials": requested - successful,
        "success_fraction": successful / requested,
        "coverage_denominator": "successful pointing trials with finite true_cl",
        "cl_convention": "u = chi2.sf(test_statistic, 2); truth is covered at confidence alpha when u >= 1-alpha",
        "coverage": [{"confidence_level": level,
                      "covered_trials": int(np.count_nonzero(finite_cl >= 1 - level)),
                      "empirical_coverage": float(np.mean(finite_cl >= 1 - level))}
                     for level in levels],
        "raw_probability_mass": float(merged["probability_sum"].sum()),
        "normalized_probability_mass": float(merged["probability"].sum()),
        "files": [str(Path(path).resolve()) for path in paths],
        "settings": {key: jobs[0][key] for key in SETTINGS},
    }
    metadata = {**summary["settings"], "requested_trials": requested,
                "successful_trials": successful, "job_count": len(jobs), "jobs": jobs}
    merged["metadata"] = np.array(json.dumps(metadata, sort_keys=True, allow_nan=False))
    return merged, summary


def export_csv(merged, output):
    """Export merged numerical results as tables for spreadsheets/text editors.

    Integer seed/trial/pixel IDs stay integers. Float formatting preserves the
    float64 values on read-back. Failed pointings have a blank true_cl cell and
    pointing_success=0; they retain their own row. No plotting imports needed.
    """
    output = Path(output)
    trial_ids = _numeric(merged, 'trial_id')
    if trial_ids.ndim != 1 or trial_ids.dtype.kind not in 'iu':
        raise ValueError('trial_id must be an integer vector')
    seeds = _numeric(merged, 'seed', trial_ids.shape)
    if seeds.dtype.kind not in 'iu':
        raise ValueError('seed must be an integer vector')
    cls = _numeric(merged, 'true_cl', trial_ids.shape, finite=False)
    valid = np.isfinite(cls)
    if np.any(np.isinf(cls)) or np.any((cls[valid] < 0) | (cls[valid] > 1)):
        raise ValueError('true_cl must be in [0, 1], or NaN for a failed pointing')
    probability = _numeric(merged, 'probability', nonnegative=True)
    if probability.ndim != 1:
        raise ValueError('probability must be a vector')
    probability_sum = _numeric(merged, 'probability_sum', probability.shape, nonnegative=True)
    best_counts = _numeric(merged, 'best_pixel_counts', probability.shape, nonnegative=True)
    metadata = json.loads(merged['metadata'].item())
    histograms = {}
    for prefix in _pull_prefixes(metadata):
        bins = _numeric(merged, f'{prefix}_bins', nonnegative=True)
        if bins.ndim != 1:
            raise ValueError(f'{prefix}_bins must be a vector')
        edges = _numeric(merged, f'{prefix}_edges', (bins.size + 1,))
        scalars = [_numeric(merged, f'{prefix}_{suffix}', ()).item() for suffix in HIST_SCALARS]
        histograms[prefix] = (bins, edges, scalars)
    output.mkdir(parents=True, exist_ok=True)
    paths = []

    def number(value):
        return format(float(value), '.17g')

    def write(filename, header, rows):
        path = output / filename
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        paths.append(path)

    write('true_cl_values.csv', ('seed', 'trial_id', 'true_cl', 'pointing_success'),
          ((int(seed), int(trial), number(cl) if success else '', int(success))
           for seed, trial, cl, success in zip(seeds, trial_ids, cls, valid)))
    write('skymap.csv', ('pixel', 'probability', 'probability_sum', 'best_pixel_counts'),
          ((pixel, number(p), number(total), number(count))
           for pixel, (p, total, count) in enumerate(zip(probability, probability_sum, best_counts))))
    if histograms:
        pairs = {'1': 'IC-SK', '2': 'SK-SNO+', '3': 'SK-JUNO'}
        write('pull_histograms.csv', ('histogram', 'pair', 'unit', 'bin_index', 'bin_left', 'bin_right', 'count'),
              ((prefix, pairs[prefix[-1]], 's' if prefix.startswith('raw') else 'dimensionless',
                index, number(edges[index]), number(edges[index + 1]), number(count))
               for prefix, (bins, edges, _) in histograms.items()
               for index, count in enumerate(bins)))
        write('pull_statistics.csv', ('histogram', 'pair', 'unit', *HIST_SCALARS),
              ((prefix, pairs[prefix[-1]], 's' if prefix.startswith('raw') else 'dimensionless',
                *(number(value) for value in scalars))
               for prefix, (_, _, scalars) in histograms.items()))
    path = output / 'metadata.json'
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    paths.append(path)
    return paths


def plot_results(merged, summary, output):
    """Draw one set of figures for the combined sample (imports are optional)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import healpy as hp

    output = Path(output)
    settings = summary["settings"]
    successful = summary["successful_trials"]
    for field, filename, title, unit in (
        ("probability", "probability_summary.png", "Mean probability map", "Probability / pixel"),
        ("best_pixel_counts", "best_pixel_counts.png", "Best-fit sky locations", "Counts / pixel"),
    ):
        hp.mollview(merged[field], nest=True, coord="C", min=0,
                    title=f"{title} ({successful} successful trials)", unit=unit)
        hp.projplot(settings["true_ra_deg"], settings["true_dec_deg"], "c*", ms=12, lonlat=True)
        hp.graticule()
        plt.savefig(output / filename, dpi=160)
        plt.close()

    cl = merged["true_cl"][np.isfinite(merged["true_cl"])]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(cl, bins=100, range=(0, 1), histtype="step", label="True-direction values")
    ax.axhline(cl.size / 100, color="black", linestyle="--", label="Uniform expectation")
    ax.set(xlabel="True-direction CL (survival probability u)", ylabel="Trials / bin",
           title=f"Confidence calibration ({cl.size} successful trials)", xlim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "true_cl_histogram.png", dpi=160)
    plt.close(fig)

    prefixes = _pull_prefixes(settings)
    if not prefixes:
        return

    levels = np.linspace(0, 1, 101)
    coverage = np.array([np.mean(cl >= 1 - level) for level in levels])
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(levels, coverage, label="Empirical coverage: u >= 1 - confidence")
    ax.plot(levels, levels, "k--", label="Calibrated expectation")
    ax.set(xlabel="Nominal confidence level", ylabel="Fraction containing true direction",
           title="Coverage conditional on successful pointing", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "coverage.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, prefix in zip(axes.flat, prefixes):
        ax.stairs(merged[f"{prefix}_bins"], merged[f"{prefix}_edges"])
        pair = {"1": "IC - SK", "2": "SK - SNO+", "3": "SK - JUNO"}[prefix[-1]]
        count = merged[f"{prefix}_count"].item()
        under, over = (merged[f"{prefix}_{flow}"].item() for flow in ("underflow", "overflow"))
        ax.set(title=f"{pair}: {count:g} entries",
               xlabel="Lag residual (s)" if prefix.startswith("raw") else "Normalized lag residual",
               ylabel="Trials / bin")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.text(0.03, 0.95, f"Underflow: {under:g}\nOverflow: {over:g}",
                transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "pulls.png", dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="A job archive or folder containing per-job mc_results.npz files")
    parser.add_argument("--output", type=Path, required=True, help="Destination for merged data and figures")
    parser.add_argument("--expected-jobs", type=int, help="Fail unless exactly this many job files are present")
    parser.add_argument("--expected-trials", type=int, help="Fail unless requested trial counts total this number")
    parser.add_argument("--no-plots", action="store_true", help="Write NPZ, CSV and JSON only; needs only NumPy")
    args = parser.parse_args(argv)
    try:
        for name in ("expected_jobs", "expected_trials"):
            value = getattr(args, name)
            if value is not None and value < 1:
                raise ValueError(f"--{name.replace('_', '-')} must be positive")
        merged, summary = merge_jobs(discover_jobs(args.input), args.expected_jobs, args.expected_trials)
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / "merged_results.npz", **merged)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        export_csv(merged, args.output)
        if not args.no_plots:
            plot_results(merged, summary, args.output)
    except (OSError, ValueError, ImportError) as error:
        print(f"Merge failed: {error}", file=sys.stderr)
        return 1
    print(f"Merged {summary['job_count']} jobs: {summary['successful_trials']}/{summary['requested_trials']} successful trials")
    print(f"Failed/missing pointing results: {summary['failed_trials']}; coverage uses successful trials only")
    print(f"Saved {args.output / 'merged_results.npz'}")
    print(f"Readable CSV tables saved in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
