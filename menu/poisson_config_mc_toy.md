The submission runs the MC CSV on Oxford's shared project at `/data/snoplus3/sin2/snewpdag-clean`. It needs the server's `venv/bin/activate` and a Linux build of the Poisson recursion extension.

Set `number_of_jobs` and `trials_per_job` in `poisson_config_mc_toy.submit`. The defaults are 200 jobs with 5 trials each. Each job uses initial seed `2000 + Process`; change 2000 in `bash/run_poisson_config_mc_toy.sh` to choose another seed base. One Python process handles all trials in a job, preserving the graph's accumulators until the final report.

After uploading the current project and preparing the server environment, submit one test job:

```bash
cd /data/snoplus3/sin2/snewpdag-clean
mkdir -p logs
condor_submit -dry-run logs/poisson_config_mc_toy.check.ads condor_submission_files/poisson_config_mc_toy.submit
condor_submit -append "number_of_jobs = 1" condor_submission_files/poisson_config_mc_toy.submit
```

Check its logs and results before submitting the full batch:

```bash
condor_submit condor_submission_files/poisson_config_mc_toy.submit
```

Condor results go into separate folders:

```text
output/poisson_config_mc_toy/cluster_<Cluster>/job_<Process>/
```

For a local run, use optional arguments for trial count, seed, and tag:

```bash
bash bash/command_poisson_config_mc_toy.sh 1000 2000 calibration_test
```

Its results go into `output/poisson_config_mc_toy/calibration_test/`. Choose any other destination with `OUTPUT_DIR`:

```bash
OUTPUT_DIR="output/my_mc_run" bash bash/command_poisson_config_mc_toy.sh 1000 2000 calibration_test
```

The sky grid defaults to `NSIDE=8` (768 pixels), matching the generalised single-toy run. Set `NSIDE` before the command to change it, for example:

```bash
NSIDE=32 bash bash/command_poisson_config_mc_toy.sh 10 2000 nside32_test
```

The launcher computes the number of sky pixels as `12 * NSIDE * NSIDE`. `NSIDE` must be a positive power of two for NESTED HEALPix. The IceCube time histogram and the pull and CL histograms keep their own bin counts.

Physical settings remain in `bash/command_poisson_config_mc_toy.sh`. Each job produces six pull histograms, one true-direction CL histogram, and two accumulated summary maps, plus their Python plotting scripts. These nine figures are produced once on the final report, regardless of the number of trials. There are no per-trial CL maps. Reusing a local tag and destination can overwrite that run's files.

Each job also saves `mc_results.npz`, a compressed NumPy data file containing:

- `probability_sum`: the sum of the normalized probability maps from successful trials.
- `best_pixel_counts`: accumulated best-fit locations, splitting a trial's weight equally between tied best pixels.
- `true_cl`: one scalar CL for each requested trial, with `NaN` for missing pointing results.
- `trial_id`: trial numbers starting at zero within that job.
- The six pull histograms, including bin edges, counts, underflow/overflow, and moments. Raw lag residuals are in seconds; normalized pulls are dimensionless.
- `metadata`: a JSON string containing the seed, requested/successful counts, physical settings, and configuration SHA-256.

No per-trial full CL maps are computed or saved. The report-only `MC_Output` node waits for all nine accumulator branches before writing this file. The archive is written atomically, so an interrupted write cannot leave a partially written `mc_results.npz`. If a job stops before reporting, its archive will be absent; the merger's expected-job check catches that.

The calibration chain starts with `TrueCL_Value` (TrueDirectionCL), which computes the scalar from `map[truth/true_sn_pixel]`. `TrueCL_Hist` and `TrueCL_Render` make the per-job histogram. `TrueCL_Values` and `TrueCL_Trials` retain the raw scalar values and their trial IDs across resets, using `clear_on: []`. The simulated truth pixel, pointing map and map accumulators all use the same grid from the launcher. The archive records `nside` in its metadata, and the merger rejects jobs with different resolutions.

The scalar uses the same convention as Chi2CL: `u = chi2.sf(Delta chi2, df=2) = exp(-Delta chi2/2)`, so the best-fit pixel has u=1. The survival function avoids loss of precision when subtracting a CDF close to 1. With the current two degrees of freedom, this has the same shape as the normalized probability map. That equivalence is specific to this calculation; CL is a tail probability, rather than probability mass assigned to a pixel.

Under a calibrated continuous chi-square approximation, the true-direction values are uniform on [0, 1], so the count histogram should be approximately flat. With 100 bins and N successful trials, expect about N/100 counts per bin. Five trials cannot meaningfully test flatness. A cumulative coverage plot instead should follow the diagonal: the fraction with u >= 1-alpha should equal alpha. For example, about 90% of true directions should have u >= 0.1.

After all jobs finish, merge one cluster's results from the project root. Replace 12345 with your actual Condor cluster number:

```bash
python snewpdag/data/merge_poisson_mc.py \
  output/poisson_config_mc_toy/cluster_12345 \
  --output output/poisson_config_mc_toy/summary_12345 \
  --expected-jobs 200 --expected-trials 1000
```

The script finds every `mc_results.npz` below the input folder. It adds the raw probability sums and then divides by their total mass, giving each successful trial equal weight even when job sizes differ. It concatenates the scalar CL arrays, sums matching pull bins and moments, and rejects incompatible settings/binning or duplicate initial seeds. Keep the CSV and physical settings unchanged within a batch. Different Condor submissions currently reuse the seed base 2000; change the seed base before combining independent batches. Do not merge reruns of the same seed.

The output folder contains `merged_results.npz`, `summary.json`, `metadata.json`, four readable CSV tables, and five figures. Open the CSV files in Excel, Numbers, or a text editor:

- `true_cl_values.csv`: one row per requested trial, with `seed`, `trial_id`, `true_cl`, and `pointing_success`. A failed pointing has a blank CL cell and success=0.
- `skymap.csv`: one row per NESTED pixel, with normalized probability, raw probability sum, and best-fit counts. See `metadata.json` for NSIDE and coordinate frame.
- `pull_histograms.csv`: bins for all six histograms, with pair name, units, lower/upper edges, and counts. Raw residuals use seconds; normalized pulls are dimensionless.
- `pull_statistics.csv`: each histogram's entry count, underflow/overflow and the sums of x, x² and x³. The moments use the corresponding powers of the stated base unit.

The figures are:

- `probability_summary.png`: the globally normalized mean probability map.
- `best_pixel_counts.png`: the distribution of best-fit locations.
- `true_cl_histogram.png`: true-direction CL counts and the flat uniform expectation.
- `coverage.png`: empirical coverage versus nominal confidence, with the ideal diagonal.
- `pulls.png`: all six merged pull histograms.

Add `--no-plots` to write NPZ, CSV and JSON without importing Matplotlib or healpy. The merger ignores `merged_results.npz`, so a summary folder inside the input directory will not be counted as another job. This reads numeric arrays directly; it does not execute the generated plotting scripts. Existing runs without `mc_results.npz` are not inputs to this merger.

NPZ is a NumPy archive for programmatic loading; ordinary document viewers do not open it. Their format-error dialog alone does not imply corruption. CSV and JSON exports provide the same numerical results as readable text, while the archive remains available for Python analysis.

Convert an already downloaded merged archive without repeating the merge or accessing the individual job folders:

```bash
python snewpdag/data/export_mc_csv.py output/result/merged_results.npz
```

This writes the four CSV tables and `metadata.json` beside the archive. Use `--output output/csv_results` to choose another destination. No plotting packages are required. Upload the updated `merge_poisson_mc.py` and `export_mc_csv.py` from `snewpdag/data/` to use these commands on Oxford.

Floating-point output now uses portable `float64`, so cluster archives can be read on Apple Silicon Macs. The merger also reads the legacy x86 Linux `longdouble` pull-moment scalars (`<f16`) from earlier exports. Upload the updated `MCOutput.py` before future cluster jobs; existing job archives can be merged locally with the updated script.

Inspect the combined raw values in Python:

```python
import numpy as np

with np.load("output/poisson_config_mc_toy/summary_12345/merged_results.npz",
             allow_pickle=False) as results:
    cl = results["true_cl"]            # length 1000 for 200 x 5 trials
    seed = results["seed"]             # job seed for each array entry
    trial_id = results["trial_id"]     # trial number within that job
    valid = np.isfinite(cl)
    print("Successful pointings:", valid.sum(), "/", cl.size)
    print("90% coverage:", np.mean(cl[valid] >= 0.1))
    probability = results["probability"]  # sums to 1
```

The coverage figures and JSON use successful pointings only; missing results are explicitly counted and retained as NaNs. Pull histograms retain their own entry counts because a pair can fit successfully even when the full pointing fails. If no job has a successful pointing, the merger reports an error because a probability map cannot be normalized.

The averaged probability map describes the Monte Carlo ensemble. It is not a joint localization of one observed supernova. The CL histogram and coverage curve test the confidence regions of the individual trials, not the averaged map.

This evaluates the pixel containing the true direction at its center, so a coarse grid can distort calibration when the confidence region is narrow. The Gaussian lag and covariance approximations also need to be checked empirically; adding the histogram does not establish that the physical confidence regions are calibrated.

The submission uses a shared filesystem (`should_transfer_files = NO`). See the [HTCondor submission reference](https://htcondor.readthedocs.io/en/latest/man-pages/condor_submit.html), [SciPy chi-square reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2.html), and [PDG statistics review](https://pdg.lbl.gov/2023/reviews/rpp2022-rev-statistics.pdf) for the submission and confidence-level conventions.
