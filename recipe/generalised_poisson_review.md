# Four-detector supernova localization: how to run the workflow

This workflow asks **which direction on the sky best explains the timing of a simulated supernova burst** in IceCube, Super-Kamiokande, SNO+, and JUNO. It tests each sky direction against all four detectors together. A **single trial** shows how the method works for one burst; a **Monte Carlo run** checks how often the method’s confidence regions contain the known source direction.

## How the method works

1. **Simulate one burst.** Pick a known source direction and generate a signal and background for each detector. The known direction is saved so we can check the result afterward.
2. **Predict the delays for each sky pixel.** The detector locations tell us how early or late the same burst would arrive at each site for a given direction. IceCube is the timing reference. If another detector should see the burst 10 ms later, shift its data 10 ms earlier to line it up with IceCube.
3. **Align and score all four signals together.** For each candidate pixel, apply those shifts, smooth the detector data and put them on a common time grid. The [joint Poisson model](../snewpdag/plugins/GeneralisedPoisson4.py) uses each detector’s sensitivity and background rate. It integrates over one unknown nonnegative signal intensity shared by all four detectors in each time bin. Adding the bin scores gives one log likelihood per pixel. The pixel with the highest score is the best fit, and the scan uses candidate directions rather than the known answer.

The default HEALPix grid (`NSIDE=8`) has **768 pixels**. The fit evaluates their centers, so choosing the correct pixel means finding the right patch of sky.

## Run it on your own computer

Use a copy of the project that includes the four-detector launchers, configurations and model files linked here. Run these commands from the repository root, the directory containing `README.md`. To create a new environment on macOS or Linux with Python 3.12 installed:

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install numpy==1.26.4 scipy==1.17.1 astropy==7.2.0 \
  healpy==1.19.0 matplotlib==3.10.9
```

Python 3.12 is the version used to check this recipe. If you already have a working environment with these packages, activate it instead. The four-detector workflow uses the model files in [models/](../models/) and runs from the checkout.

### 1. Inspect one simulated burst

```bash
bash bash/command_generalised_single_toy.sh 2000 single_demo
```

The [single-trial launcher](../bash/command_generalised_single_toy.sh) takes **seed** and **run name**. At the end it sends one simulated trial through the [single-trial configuration](../snewpdag/data/generalised_poisson_config_single_toy.csv). Look in `output/generalised_single_toy/single_demo/` for:

- **`Relative_map` PNG:** start here to see which sky directions fit well. The best pixel has value 1; a value of 0.1 means one tenth of the best pixel’s likelihood. The other map, `Map`, rescales the raw log likelihood for display and can make weak ridges look brighter.
- **`*-lags-*.csv`:** the geometric delays for each pixel, in seconds. The arrival difference is detector time minus IceCube time; the shift actually added to that detector’s timestamps has the opposite sign.
- **`*-scan-*.csv`:** the delays, histogram count summaries, and likelihood scores side by side for every pixel. Use it to see what changed between pixels.

### 2. Repeat for a small Monte Carlo check

```bash
bash bash/command_generalised_mc_toy.sh 5 2000 mc_demo
```

The [Monte Carlo launcher](../bash/command_generalised_mc_toy.sh) takes **number of trials**, **initial seed**, and **run name**. It sends all trials through the [Monte Carlo configuration](../snewpdag/data/generalised_poisson_config_mc_toy.csv) in one Python process, writes an archive, and runs the merger for you. Five trials are enough to check that the workflow runs and writes results. Use many more to judge calibration. Open `output/generalised_mc_toy/mc_demo/`:

| File | What it shows |
| --- | --- |
| `true_cl_histogram.png` | How well the true pixel fits across trials, compared with a flat reference for continuous, calibrated scores. |
| `probability_summary.png` | The mean sky map across successful trials. Each trial’s likelihood weights sum to 1 before averaging. |
| `best_pixel_counts.png` | How often each pixel won. Ties share one trial’s count. |
| `true_cl_values.csv` | One row per trial, including its seed, trial ID, and true-pixel score. Failed trials have a blank score. |
| `summary.json` | Requested and successful trial counts, and measured coverage at 68.27%, 90%, and 95%. |
| `skymap.csv` | One row per sky pixel with its mean probability weight and best-fit count. |
| `merged_results.npz` | The combined arrays for further analysis in Python. |

Use a new run name to keep earlier results. The seed initializes one random stream for the run; each trial draws from that stream in turn. Use the same settings and seed to repeat a run.

### Settings to try

Start by changing one setting at a time and giving each run a new name. For example, to try a finer Monte Carlo sky grid without editing a file:

```bash
NSIDE=16 bash bash/command_generalised_mc_toy.sh 5 2000 mc_finer_grid
```

Set `NSIDE` before the Monte Carlo command. Use a power of two: 4, 8, and 16 give 192, 768, and 3,072 sky pixels. Doubling it gives four times as many directions to score. The single-trial sample uses `NSIDE=8` in its configuration; the environment setting above applies only to the Monte Carlo launcher. Both launchers accept an optional `OUTPUT_DIR` environment variable to choose an explicit destination.

For changes to the simulation or analysis itself, edit the **Physical settings used by the CSV** block in the launcher you are running. The Bash files hold the defaults; this table explains what each setting changes:

| Setting | What to change it for |
| --- | --- |
| `RA`, `DEC` | Move the simulated source to another point on the sky (degrees). |
| `DISTANCE` | Try a nearer or farther source (kiloparsecs). |
| `MODEL`, `CHANNEL` | Choose a different light curve from `models/`; make sure both required detector model files exist for that combination. |
| `YIELD_*`, `BG_*`, `SEN_*` | Change the assumed signal counts, background rates, or detector sensitivities. The suffix identifies the detector. |
| `WINDOW_START`, `WINDOW_STOP`, `BIN_WIDTH` | Change the time interval or bin width (seconds). Choose a window duration that divides exactly into the chosen bins; the launcher calculates the bin count for you. |
| `SIGMA_GND`, `IMPACT_RANGE` | Change how widely each detection is spread in time during smoothing (seconds). |

## How to read the confidence check

In one trial, let $P_p$ be a pixel’s likelihood weight after normalizing the map to sum to 1, and $P_{\mathrm{best}}$ be the largest weight. The fit penalty is

$$
T_p=-2\log(P_p/P_{\mathrm{best}}).
$$

The code compares that penalty with the upper tail of a chi-square distribution with two degrees of freedom, one for each sky coordinate. For two degrees of freedom, the upper-tail score is $u_p=e^{-T_p/2}=P_p/P_{\mathrm{best}}$. So $u_p=1$ at the best fit, and it is not the probability that the source is in that pixel.

A **nominal 90% region** keeps pixels with $u_p\ge 0.10$. To check it, count the fraction of successful trials where the true pixel passes that cutoff. If 910 out of 1,000 pass, the measured coverage for that simulation is 91%. Use the coverage numbers in `summary.json` alongside the histogram.

The chi-square distribution is a reference, not a guarantee. Smoothing makes neighboring time bins share data, so the score is a Poisson approximation. The finite sky grid can also give an exact $u=1$ whenever the true pixel wins. A pile-up there means the correct **patch** often won; it does not locate the source exactly or by itself prove good or bad coverage. Coverage applies to the simulated source and detector settings used in the run.

## Run a larger batch on Oxford

Use the same checkout on a filesystem accessible to the workers, with the Python environment set up on Oxford. Start by opening the [sample HTCondor submit file](../condor_submission_files/generalised_mc_toy.submit):

| Submit setting | What it controls |
| --- | --- |
| `project_root` | The absolute path to your checkout on the cluster. Replace the sample path if you are running from your own copy. |
| `number_of_jobs`, `trials_per_job` | The defaults are 200 jobs of 5 trials, for 1,000 requested trials. Their product is the total to pass to the merger. |
| `nside` | Sky grid resolution for every job in the batch. This is the cluster equivalent of setting `NSIDE` in the local Monte Carlo command. |
| `seed_base` | Starting seed for the first job. With the sample base of 2000, the 200 jobs use seeds 2000–2199. For a separate batch you plan to combine with this one, choose a nonoverlapping range, such as one starting at 2200. |
| `run_name` | Name of the folder directly under `output/`. Use letters, digits, underscores or hyphens, and start with a letter or digit. |
| `memory_per_job` | Memory to request for each worker. A finer grid may need more memory; try a small job first. |

The [sample worker](../bash/run_generalised_mc_toy.sh) receives the job number, trials per job, cluster ID, grid resolution, seed base, and run name from Condor. It adds the job number to the seed base, then calls the same Monte Carlo launcher as the local recipe. Each worker writes an archive to `output/<run_name>/cluster_<ID>/job_<process>/mc_results.npz`. It leaves the plots to the merger. Keep the worker and submit file from the same repository version; for normal runs, edit the settings in the submit file and leave the worker arguments as supplied.

### Test and submit

From the repository root on the submit host, start with one job of one trial. The `-append` options override settings for this submission only:

```bash
mkdir -p logs
submit=condor_submission_files/generalised_mc_toy.submit
condor_submit -maxjobs 1 \
  -append "number_of_jobs = 1" -append "trials_per_job = 1" "$submit"
```

Save the cluster ID printed by Condor. When the test job finishes, check its error log in `logs/` and look for `mc_results.npz` under `output/generalised_mc_toy/cluster_<ID>/job_0/` (using the sample run name). Once that works, submit the full batch:

```bash
condor_submit "$submit"
```

The full batch gets a **new cluster ID**. Use that ID in the merge command below and leave the test job out of the production sample. To name the full run without editing the submit file, use `condor_submit -append "run_name = my_calibration" "$submit"` instead.

## Merge all 200 jobs into one Monte Carlo summary

After the full batch finishes, run [merge_poisson_mc.py](../snewpdag/data/merge_poisson_mc.py) from the repository root. Give it the **single cluster folder** containing the 200 job subfolders. You do not need to list the archive files one by one.

This example uses the sample run name and job counts. Replace `12345` with your full batch’s cluster ID:

```bash
source venv/bin/activate
cluster=12345
runs=output/generalised_mc_toy
python snewpdag/data/merge_poisson_mc.py "$runs/cluster_$cluster" \
  --output "$runs/summary_$cluster" --expected-jobs 200 --expected-trials 1000
```

The script looks for `mc_results.npz` in the job subfolders. The two `--expected` options check that all 200 archives are present and account for 1,000 **requested** trials. Adjust both numbers if you changed the submit settings, and adjust `runs` if you used a custom run name. If the archive count is short, check the cluster queue or history and the corresponding `.err` files in `logs/` before merging again. The merger also rejects duplicate job seeds and incompatible settings, such as different sky grids or source directions.

The merger pools the individual trial scores and adds the two sky maps across jobs. It divides the summed probability weights so that every successful trial contributes equally, even if jobs ran different numbers of trials. It preserves rows for unsuccessful trials and reports them separately; coverage is calculated among trials with a valid true-pixel score.

Open `output/generalised_mc_toy/summary_<ID>/`. Start with `summary.json` to confirm the job count, the number of successful trials, and measured coverage. The folder also contains the confidence histogram, the mean probability map, the best-fit count map, and the CSV and NumPy files described in the local recipe. A message such as `Merged 200 jobs: 1000/1000 successful trials` confirms the full batch was included and every trial yielded a result.

If the job archives are already on your Mac, run the same merge command there with the path to your local copy of the cluster folder. Otherwise, merge on Oxford and download just the `summary_<ID>` folder. Add `--no-plots` if you only want the numerical files.

## Optional: check the geometry by itself

The [delay exporter](../snewpdag/data/export_detector_lags.py) checks the predicted delays without generating detector data. Run `python -m snewpdag.data.export_detector_lags --output output/detector_lags.csv` from the repository root.

