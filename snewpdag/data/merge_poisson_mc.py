#!/usr/bin/env python3
r"""Make one summary from completed Poisson Monte Carlo jobs.

Example:
    python snewpdag/data/merge_poisson_mc.py output/poisson_config_mc_toy/cluster_123 \
        --output output/poisson_config_mc_toy/summary_123 \
        --expected-jobs 200 --expected-trials 1000

Pass one job archive or a directory containing mc_results.npz files.
Start with main() for the command-line steps, or merge_jobs() for the math:

1. Check that the jobs use the same analysis settings and different seeds.
2. Add their sky maps and any lag pull histograms. Keep one row per trial.
3. Normalize the summed probability map and measure confidence coverage.
4. Write an archive, CSV tables, and summary plots.

The script reads numerical arrays directly. It does not rerun the simulations
or execute the per-job plotting scripts.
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
SKY_TOTALS = ("probability_sum", "best_pixel_counts")
COVERAGE_LEVELS = (0.6827, 0.90, 0.95)
DETECTOR_PAIRS = {"1": ("IC", "SK"), "2": ("SK", "SNO+"), "3": ("SK", "JUNO")}

# Jobs are pooled only if these settings match. The seed and number of
# trials can differ between jobs.
SETTINGS = ("schema_version", "config_sha256", "analysis", "nside", "ordering",
            "frame", "true_ra_deg", "true_dec_deg", "pull_histograms")


def main(argv=None):
    """Read the input, combine the jobs, and write the summary files."""
    args = _parse_args(argv)
    try:
        for option, count in (("--expected-jobs", args.expected_jobs),
                              ("--expected-trials", args.expected_trials)):
            if count is not None and count < 1:
                raise ValueError(f"{option} must be positive")

        job_paths = discover_jobs(args.input)
        merged, summary = merge_jobs(
            job_paths, expected_jobs=args.expected_jobs, expected_trials=args.expected_trials
        )
        _write_summary(merged, summary, args.output)
        if not args.no_plots:
            plot_results(merged, summary, args.output)
    except (OSError, ValueError, ImportError) as error:
        print(f"Merge failed: {error}", file=sys.stderr)
        return 1

    _print_summary(summary, args.output)
    return 0


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="A job archive or folder containing per-job mc_results.npz files")
    parser.add_argument("--output", type=Path, required=True, help="Destination for merged data and figures")
    parser.add_argument("--expected-jobs", type=int, help="Fail unless exactly this many job files are present")
    parser.add_argument("--expected-trials", type=int, help="Fail unless requested trial counts total this number")
    parser.add_argument("--no-plots", action="store_true", help="Write NPZ, CSV and JSON only; needs only NumPy")
    return parser.parse_args(argv)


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


def merge_jobs(paths, expected_jobs=None, expected_trials=None):
    """Combine comparable jobs, giving each successful trial equal weight."""
    paths = list(paths)
    if not paths:
        raise ValueError("No job files to merge")
    if expected_jobs is not None and len(paths) != expected_jobs:
        raise ValueError(f"Expected {expected_jobs} jobs, found {len(paths)}")

    merged = {}
    jobs = []
    trial_ids = []
    trial_seeds = []
    true_scores = []
    seen_seeds = set()
    for path in paths:
        metadata, arrays = load_job(path)
        seed = metadata["seed"]
        if seed in seen_seeds:
            raise ValueError(f"Duplicate initial seed {seed}: {path}; reruns reuse the same RNG stream")
        seen_seeds.add(seed)

        # The first job defines the grid, analysis settings, and pull bin edges.
        prefixes = _pull_prefixes(metadata)
        if jobs:
            _check_compatible_job(path, metadata, arrays, jobs[0], merged)
        else:
            for prefix in prefixes:
                name = f"{prefix}_edges"
                merged[name] = arrays[name].copy()
        _add_job_totals(merged, arrays, prefixes)

        # Trial IDs restart at zero in each job. The seed identifies the stream;
        # keep both even if a trial failed and its score is NaN.
        trial_ids.append(arrays["trial_id"])
        trial_seeds.append(np.full(metadata["requested_trials"], seed, dtype=np.int64))
        true_scores.append(arrays["true_cl"])
        jobs.append(metadata)

    requested = sum(job["requested_trials"] for job in jobs)
    successful = sum(job["successful_trials"] for job in jobs)
    if expected_trials is not None and requested != expected_trials:
        raise ValueError(f"Expected {expected_trials} requested trials, found {requested}")
    if not successful:
        raise ValueError("No successful pointing trials; cannot normalize a probability map")
    # Each successful trial supplied a normalized map. Divide only after
    # adding all jobs, so a job with more successful trials contributes more.
    total_probability_mass = merged["probability_sum"].sum()
    merged["probability"] = merged["probability_sum"] / total_probability_mass
    merged["trial_id"] = np.concatenate(trial_ids)
    merged["seed"] = np.concatenate(trial_seeds)
    merged["true_cl"] = np.concatenate(true_scores)

    settings = {key: jobs[0][key] for key in SETTINGS}
    summary = {
        "job_count": len(jobs), "requested_trials": requested,
        "successful_trials": successful, "failed_trials": requested - successful,
        "success_fraction": successful / requested,
        "coverage_denominator": "successful pointing trials with finite true_cl",
        "cl_convention": "u = chi2.sf(test_statistic, 2); truth is covered at confidence alpha when u >= 1-alpha",
        "coverage": _coverage_at_levels(_successful_scores(merged), COVERAGE_LEVELS),
        "raw_probability_mass": float(total_probability_mass),
        "normalized_probability_mass": float(merged["probability"].sum()),
        "files": [str(Path(path).resolve()) for path in paths],
        "settings": settings,
    }
    metadata = {
        **settings,
        "requested_trials": requested,
        "successful_trials": successful,
        "job_count": len(jobs),
        "jobs": jobs,
    }
    merged["metadata"] = np.array(json.dumps(metadata, sort_keys=True, allow_nan=False))
    return merged, summary


def _check_compatible_job(path, metadata, arrays, first_job, merged):
    for key in SETTINGS:
        if metadata[key] != first_job[key]:
            raise ValueError(f"Incompatible metadata {key}: {path}")
    for prefix in _pull_prefixes(metadata):
        field = f"{prefix}_edges"
        if not np.array_equal(arrays[field], merged[field]):
            raise ValueError(f"Incompatible histogram edges {prefix}: {path}")


def _add_job_totals(merged, arrays, pull_prefixes):
    """Add counts, histogram moments, and map weights, never bin edges."""
    fields_to_sum = list(SKY_TOTALS)
    for prefix in pull_prefixes:
        fields_to_sum.extend(f"{prefix}_{field}" for field in ("bins", *HIST_SCALARS))
    for field in fields_to_sum:
        if field in merged:
            merged[field] += arrays[field]
        else:
            merged[field] = np.array(arrays[field], dtype=float, copy=True)


def _successful_scores(merged):
    scores = merged["true_cl"]
    return scores[np.isfinite(scores)]


def _coverage_at_levels(scores, levels):
    """Count how often the nominal region includes the true direction."""
    results = []
    for level in levels:
        # true_cl is an upper-tail probability: 90% coverage tests u >= 0.10.
        inside_region = scores >= 1 - level
        results.append({
            "confidence_level": level,
            "covered_trials": int(np.count_nonzero(inside_region)),
            "empirical_coverage": float(np.mean(inside_region)),
        })
    return results


# Read and check one job archive.

def load_job(path):
    """Read one job and name the file if any checks fail."""
    try:
        arrays = {}
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if member.endswith(".npy"):
                    field = member[:-4]
                    arrays[field] = _load_array(archive.read(member), field)

        metadata = _read_job_metadata(arrays)
        _check_trial_data(arrays, metadata)
        _check_job_histograms(arrays, metadata)
        return metadata, arrays
    except (OSError, ValueError, TypeError, KeyError, SyntaxError, BadZipFile, EOFError) as error:
        raise ValueError(f"{path}: {error}") from error


def _read_job_metadata(arrays):
    """Read the settings and counts saved with each job."""
    raw_metadata = arrays.get("metadata")
    if raw_metadata is None or raw_metadata.shape != () or raw_metadata.dtype.kind != "U":
        raise ValueError("metadata must be a scalar JSON string")
    metadata = json.loads(raw_metadata.item())
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a JSON object")
    # Older pairwise jobs stored pull histograms without an explicit flag.
    metadata.setdefault("pull_histograms", True)
    _pull_prefixes(metadata)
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
    if (not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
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

    return metadata


def _check_trial_data(arrays, metadata):
    """Check that the arrays account for every requested trial."""
    requested = metadata["requested_trials"]
    successful = metadata["successful_trials"]
    nside = metadata["nside"]
    sky_shape = (12 * nside * nside,)

    # Each successful trial contributes one unit of weight to each sky map.
    for name in SKY_TOTALS:
        values = _numeric(arrays, name, sky_shape, nonnegative=True)
        if not np.isclose(values.sum(), successful, rtol=1e-7, atol=1e-9):
            raise ValueError(f"{name} total does not equal successful_trials")
    trial_ids = _numeric(arrays, "trial_id", (requested,))
    if trial_ids.dtype.kind not in "iu" or not np.array_equal(trial_ids, np.arange(requested)):
        raise ValueError("trial_id must enumerate every requested trial from zero")
    scores = _numeric(arrays, "true_cl", (requested,), finite=False)
    valid = np.isfinite(scores)
    if np.any(np.isinf(scores)) or np.any((scores[valid] < 0) | (scores[valid] > 1)):
        raise ValueError("true_cl must be between 0 and 1, or NaN for failed trials")
    if int(valid.sum()) != successful:
        raise ValueError("Finite true_cl count does not equal successful_trials")


def _check_job_histograms(arrays, metadata):
    """Check optional lag pull histograms separately from pointing results."""
    requested = metadata["requested_trials"]
    # A pair can fit even if the full sky fit fails, so use the requested count.
    for prefix in _pull_prefixes(metadata):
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
        underflow = float(arrays[f"{prefix}_underflow"])
        overflow = float(arrays[f"{prefix}_overflow"])
        # Hist1D can count the upper edge in both the final bin and overflow.
        # Check each subtotal against count rather than adding them together.
        if bins.sum() > count or underflow > count or overflow > count:
            raise ValueError(f"{prefix} bin/flow counts exceed its entry count")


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


# Save data and make the plots.

def _write_summary(merged, summary, output):
    """Save numerical outputs before making any optional figures."""
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "merged_results.npz", **merged)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    export_csv(merged, output)


def _print_summary(summary, output):
    successful = summary["successful_trials"]
    requested = summary["requested_trials"]
    failed = summary["failed_trials"]
    print(f"Merged {summary['job_count']} jobs: {successful}/{requested} successful trials")
    print(f"Failed/missing pointing results: {failed}; coverage uses successful trials only")
    print(f"Saved {output / 'merged_results.npz'}")
    print(f"Readable CSV tables saved in {output}")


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
    scores = _numeric(merged, 'true_cl', trial_ids.shape, finite=False)
    has_pointing = np.isfinite(scores)
    if np.any(np.isinf(scores)) or np.any((scores[has_pointing] < 0) | (scores[has_pointing] > 1)):
        raise ValueError('true_cl must be in [0, 1], or NaN for a failed pointing')
    probability = _numeric(merged, 'probability', nonnegative=True)
    if probability.ndim != 1:
        raise ValueError('probability must be a vector')
    probability_sum = _numeric(merged, 'probability_sum', probability.shape, nonnegative=True)
    best_counts = _numeric(merged, 'best_pixel_counts', probability.shape, nonnegative=True)
    metadata = json.loads(merged['metadata'].item())
    histograms = _read_export_histograms(merged, metadata)
    output.mkdir(parents=True, exist_ok=True)
    paths = []

    def write_table(filename, header, rows):
        path = output / filename
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        paths.append(path)

    trial_rows = (
        (int(seed), int(trial), _format_float(score) if success else '', int(success))
        for seed, trial, score, success in zip(seeds, trial_ids, scores, has_pointing)
    )
    write_table('true_cl_values.csv', ('seed', 'trial_id', 'true_cl', 'pointing_success'), trial_rows)

    pixel_rows = (
        (pixel, _format_float(weight), _format_float(total), _format_float(count))
        for pixel, (weight, total, count) in enumerate(zip(probability, probability_sum, best_counts))
    )
    write_table('skymap.csv', ('pixel', 'probability', 'probability_sum', 'best_pixel_counts'), pixel_rows)

    if histograms:
        write_table(
            'pull_histograms.csv',
            ('histogram', 'pair', 'unit', 'bin_index', 'bin_left', 'bin_right', 'count'),
            _pull_bin_rows(histograms),
        )
        write_table(
            'pull_statistics.csv', ('histogram', 'pair', 'unit', *HIST_SCALARS),
            _pull_statistics_rows(histograms),
        )
    path = output / 'metadata.json'
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    paths.append(path)
    return paths


def _read_export_histograms(merged, metadata):
    histograms = {}
    for prefix in _pull_prefixes(metadata):
        bins = _numeric(merged, f'{prefix}_bins', nonnegative=True)
        if bins.ndim != 1:
            raise ValueError(f'{prefix}_bins must be a vector')
        edges = _numeric(merged, f'{prefix}_edges', (bins.size + 1,))
        statistics = [_numeric(merged, f'{prefix}_{field}', ()).item() for field in HIST_SCALARS]
        histograms[prefix] = bins, edges, statistics
    return histograms


def _format_float(value):
    # Keep enough digits to recover the original float64 when reading the CSV.
    return format(float(value), '.17g')


def _pull_table_labels(prefix):
    pair = '-'.join(DETECTOR_PAIRS[prefix[-1]])
    unit = 's' if prefix.startswith('raw') else 'dimensionless'
    return prefix, pair, unit


def _pull_bin_rows(histograms):
    for prefix, (bins, edges, _) in histograms.items():
        labels = _pull_table_labels(prefix)
        for index, count in enumerate(bins):
            yield (
                *labels, index, _format_float(edges[index]),
                _format_float(edges[index + 1]), _format_float(count),
            )


def _pull_statistics_rows(histograms):
    for prefix, (_, _, statistics) in histograms.items():
        yield (*_pull_table_labels(prefix), *(_format_float(value) for value in statistics))


def plot_results(merged, summary, output):
    """Draw the combined figures. Keep plot dependencies optional."""
    import matplotlib
    matplotlib.use("Agg")

    output = Path(output)
    settings = summary["settings"]
    scores = _successful_scores(merged)
    _plot_skymaps(merged, settings, summary["successful_trials"], output)
    _plot_confidence_histogram(scores, output)

    # Keep the original detector-pair report (including its coverage plot).
    # The four-detector report has no pull histograms and uses three figures.
    prefixes = _pull_prefixes(settings)
    if prefixes:
        _plot_coverage_curve(scores, output)
        _plot_lag_pulls(merged, prefixes, output)


def _plot_skymaps(merged, settings, successful, output):
    import matplotlib.pyplot as plt
    import healpy as hp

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


def _plot_confidence_histogram(scores, output):
    import matplotlib.pyplot as plt

    n_bins = 100
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(scores, bins=n_bins, range=(0, 1), histtype="step", label="True-direction values")
    # Under a calibrated continuous reference, the scores are uniform on [0, 1].
    ax.axhline(scores.size / n_bins, color="black", linestyle="--", label="Uniform expectation")
    ax.set(xlabel="True-direction CL (survival probability u)", ylabel="Trials / bin",
           title=f"Confidence calibration ({scores.size} successful trials)", xlim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "true_cl_histogram.png", dpi=160)
    plt.close(fig)


def _plot_coverage_curve(scores, output):
    import matplotlib.pyplot as plt

    levels = np.linspace(0, 1, 101)
    coverage = [point["empirical_coverage"] for point in _coverage_at_levels(scores, levels)]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(levels, coverage, label="Empirical coverage: u >= 1 - confidence")
    ax.plot(levels, levels, "k--", label="Calibrated expectation")
    ax.set(xlabel="Nominal confidence level", ylabel="Fraction containing true direction",
           title="Coverage conditional on successful pointing", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "coverage.png", dpi=160)
    plt.close(fig)


def _plot_lag_pulls(merged, prefixes, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, prefix in zip(axes.flat, prefixes):
        ax.stairs(merged[f"{prefix}_bins"], merged[f"{prefix}_edges"])
        pair = " - ".join(DETECTOR_PAIRS[prefix[-1]])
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


# Compatibility with job archives from older Linux builds.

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
        # Read just enough of the NumPy header to recognize the legacy scalar.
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
        encoding = 'utf8' if version == (3, 0) else 'latin1'
        header = ast.literal_eval(stream.read(length).decode(encoding))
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
        # The first 10 bytes contain the value. The rest are alignment padding.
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


if __name__ == "__main__":
    raise SystemExit(main())
