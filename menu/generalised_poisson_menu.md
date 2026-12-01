# Four-detector supernova localization: run menu

Pick what you want to do. All commands start from the repository root, where `README.md` is.

| I want to… | Go to |
| --- | --- |
| See which analysis nodes the workflow uses | [Analysis flowchart](#analysis-flowchart) |
| Set up Python for the first time | [A. Set up Python](#a-set-up-python) |
| See the sky map for one simulated burst | [B. Run one burst](#b-run-one-burst) |
| Run a few trials and check the outputs locally | [C. Run a small Monte Carlo](#c-run-a-small-monte-carlo) |
| Change the source, detector settings, or sky grid | [D. Change settings](#d-change-settings) |
| Submit a large batch on Oxford | [E. Submit a batch on Oxford](#e-submit-a-batch-on-oxford) |
| Combine jobs that have already finished | [F. Merge completed jobs](#f-merge-completed-jobs) |
| Understand the maps and confidence scores | [G. Read the results](#g-read-the-results) |

**What the workflow does:** It simulates a burst in IceCube, Super-Kamiokande, SNO+, and JUNO. Each candidate sky pixel predicts a different set of arrival delays. If a detector should see the burst 10 ms after IceCube, the workflow shifts its data 10 ms earlier to line it up. It smooths the aligned data and puts all four signals on a common time grid. The [joint Poisson model](../snewpdag/plugins/GeneralisedPoisson4.py) integrates over an unknown signal intensity shared by the four detectors in each time bin. The pixel with the highest score (log-likelihood) is the best fit. Monte Carlo trials repeat this process to check how often the fitted confidence region contains the known source.

## Analysis flowchart

The boxes use node names from the [single-trial configuration](../snewpdag/data/generalised_poisson_config_single_toy.csv) and the [Monte Carlo configuration](../snewpdag/data/generalised_poisson_config_mc_toy.csv). Both use the same four-detector fit. The chart leaves out the diagnostic CSV steps to focus on the analysis.

```mermaid
flowchart TD
    control["Control (Pass)"] --> truth["SN-times (gen.TrueTimes)"]
    truth --> setup["SN (Write)"]
    setup --> simulate["Generate IceCube, Super-K, SNO+, and JUNO data"]
    simulate --> lagArray["Lag_array (TimeLagArray)"]
    lagArray --> smooth["Smooth_Histograms"]
    smooth --> like["Like (GeneralisedPoisson4)"]

    subgraph single["Single-trial maps"]
        rawSky["Skymap"] --> rawPlot["Map (Mollview)"]
        relativeSky["Relative_skymap"] --> relativePlot["Relative_map (Mollview)"]
    end

    subgraph monteCarlo["Monte Carlo job"]
        ratio["LR_Map (LR = 'likelihood ratio')"] --> trueCl["TrueCL_Value (TrueDirectionCL)"]
        trueCl --> probMap["Prob_Map (Chi2Prob)"]
        probMap --> probSum["ProbMap_Acc"]
        trueCl --> bestCounts["Point_Count"]
        trueCl --> clValues["TrueCL_Values"]
        clValues --> clTrials["TrueCL_Trials"]
        probSum --> mcOutput["MC_Output (MCOutput)"]
        bestCounts --> mcOutput
        clTrials --> mcOutput
        mcOutput --> archive[("mc_results.npz")]
    end

    like --> rawSky
    like --> relativeSky
    like --> ratio
    archive --> merge["merge_poisson_mc.py"]
    merge --> summary(["Summary plots and tables"])
```

| Part of the chart | What the nodes do |
| --- | --- |
| Simulate the detector data | `SN-times` calculates the true arrival times. The grouped detector step creates an IceCube histogram (`ops.NewHist1D`) and time series for the other three detectors (`ops.NewTimeSeries`), then adds background (`gen.Uniform`) and signal (`gen.GenTimeDist_IceCube` or `gen.GenTimeDist`). |
| Scan the sky | `Lag_array` predicts the three delays relative to IceCube at each pixel. `Smooth_Histograms` (`FourTimeSeriesTo4Hist_Smoothing_Toy`) applies those delays and bins the four smoothed signals. `Like` computes their joint log likelihood at each pixel. |
| Inspect a single trial | `Skymap` and `Relative_skymap` both use `LikelihoodScanToSkymap`. They show the same fit on two scales: rescaled log likelihood and relative likelihood. |
| Summarize many trials | `LR_Map` uses `LikelihoodScanToSkymap` in `likelihood_ratio` mode. `TrueCL_Value` reads the confidence score at the simulated true pixel. `Prob_Map` normalizes the pixel weights; `ProbMap_Acc` sums them across trials. `Point_Count` counts best-fit pixels, and the two `TrueCL` accumulators save scores and trial IDs. |

`MC_Output` writes one archive per job. The merge script runs after SNEWPDAG, either automatically for a local run ([C](#c-run-a-small-monte-carlo)) or after the Oxford jobs finish ([F](#f-merge-completed-jobs)). It produces the confidence histogram, mean probability map, and best-fit count map.

## A. Set up Python

1. **Get the workflow files.** Use a checkout with the sample launchers, configurations, and [model files](../models/). Open a terminal at the repository root.
2. **Activate an existing environment or create one.** If you already have a working Python environment with the packages below, activate it. Otherwise, install Python 3.12 and run:

   ```bash
   python3.12 -m venv venv
   source venv/bin/activate
   python -m pip install numpy==1.26.4 scipy==1.17.1 astropy==7.2.0 \
     healpy==1.19.0 matplotlib==3.10.9
   ```

   These are the package versions used to check the recipe.

## B. Run one burst

1. **Run the [single-trial launcher](../bash/command_generalised_single_toy.sh).** Give it a seed and a run name. It uses the [single-trial configuration](../snewpdag/data/generalised_poisson_config_single_toy.csv).

   ```bash
   bash bash/command_generalised_single_toy.sh 2000 single_demo
   ```

2. **Open `output/generalised_single_toy/single_demo/`.** Start with the `Relative_map` PNG. The best pixel scores 1; a score of 0.1 means one tenth of the best pixel’s likelihood. The other map, `Map`, rescales log likelihoods for display.

   To see why a pixel scored as it did, open the `*-scan-*.csv` for its predicted lags, histogram counts, and scores. The `*-lags-*.csv` shows delays in seconds. The arrival difference is detector time minus IceCube time; the shift added to the detector’s timestamps has the opposite sign.

## C. Run a small Monte Carlo

1. **Run the [Monte Carlo launcher](../bash/command_generalised_mc_toy.sh).** Its arguments are trial count (e.g. 2), initial seed (e.g. 5), and run name (e.g. mc_demo).

   ```bash
   bash bash/command_generalised_mc_toy.sh 2 5 mc_demo
   ```

2. **Open `output/generalised_mc_toy/mc_demo/summary.json`.** Check the requested and successful trial counts. The launcher runs the [Monte Carlo configuration](../snewpdag/data/generalised_poisson_config_mc_toy.csv) and merges the results for you. Two trials are enough to check the setup; use a larger batch to assess calibration. See [G](#g-read-the-results) for the plots and data files.

Each run starts one random stream from its initial seed. The trials use that stream in turn. Use the same seed and settings to repeat a run, and a new run name to keep the previous output.

## D. Change settings

1. **Choose a setting to vary.** For a finer sky grid, set `NSIDE` before the Monte Carlo command:

   ```bash
   NSIDE=16 bash bash/command_generalised_mc_toy.sh 2 5 mc_finer_grid
   ```

   Use a power of two: 4, 8, and 16 give 192, 768, and 3,072 sky pixels. A finer grid takes longer to scan. The single-trial sample has a fixed grid of `NSIDE=8`; this override is for Monte Carlo only. For an explicit output path, either launcher accepts `OUTPUT_DIR`.

2. **If you want to change the physics, edit the launcher you’ll run.** Look for **Physical settings used by the CSV**. The Bash files hold the defaults:

   | Change | Setting |
   | --- | --- |
   | Source position in degrees | `RA`, `DEC` |
   | Source distance in kiloparsecs | `DISTANCE` |
   | Choice of light curve | `MODEL`, `CHANNEL`. Check that both required detector model files exist. |
   | Detector signal counts, background rates, or sensitivities | `YIELD_*`, `BG_*`, `SEN_*`. Each suffix identifies the detector. |
   | Time window or bin width in seconds | `WINDOW_START`, `WINDOW_STOP`, `BIN_WIDTH`. The duration must divide into a whole number of bins. |
   | How far each detection is spread in time, in seconds | `SIGMA_GND`, `IMPACT_RANGE` (default: `IMPACT_RANGE` = 5 * `SIGMA_GND` as the Gaussian function decays faste enough) |

3. **Run again with a new name.** Change one setting at a time so you can tell what made the difference.

## E. Submit a batch on Oxford

1. **Set up the checkout on Oxford.** The Condor workers need access to the same files and Python environment. Open the [sample submit file](../condor_submission_files/generalised_mc_toy.submit) and set `project_root` to the absolute path of your shared checkout. Then choose any settings you want to change:

   | Submit setting | What it controls |
   | --- | --- |
   | `number_of_jobs`, `trials_per_job` | Default: 200 jobs of 5 trials, for 1,000 requested trials. |
   | `nside` | Sky resolution for every job. Default: 8. |
   | `seed_base` | The worker adds its job number to this seed. The default batch uses 2000–2199. Use a nonoverlapping range if you plan to combine separate batches with the same settings. |
   | `run_name` | Folder name directly under `output/`. Start with a letter or digit, and use only letters, digits, underscores, or hyphens. |
   | `memory_per_job` | Memory to request for each job. Test a small batch when you try a finer grid. |

   The submit file passes the process ID, trial count, cluster ID, grid resolution, seed base, and run name to the [sample worker](../bash/run_generalised_mc_toy.sh). The worker calls the same Monte Carlo launcher you used in [C](#c-run-a-small-monte-carlo). It writes `output/<run_name>/cluster_<ID>/job_<process>/mc_results.npz` and leaves plotting to the merger. Keep the worker and submit file from the same checkout.

2. **Submit one job with one trial.** The `-append` options only change this submission:

   ```bash
   mkdir -p logs
   condor_submit -maxjobs 1 \
     -append "number_of_jobs = 1" -append "trials_per_job = 1" \
     condor_submission_files/generalised_mc_toy.submit
   ```

3. **Check that the test writes `mc_results.npz`.** Use the cluster ID printed by Condor to locate the archive in `output/<run_name>/cluster_<ID>/job_0/` and its error log in `logs/`.

4. **Submit the full batch.** Once the test works, run the command below. Save the **new cluster ID**; keep the test result separate from the full batch.

   ```bash
   condor_submit condor_submission_files/generalised_mc_toy.submit
   ```

   To name the output folder for this submission without editing the file, add `-append "run_name = my_calibration"` before the submit file in the command.

## F. Merge completed jobs

1. **Choose the folder for the full batch.** Wait until its jobs finish. The input is one cluster folder, such as `output/generalised_mc_toy/cluster_12345/`. [merge_poisson_mc.py](../snewpdag/data/merge_poisson_mc.py) finds the `mc_results.npz` files in its job subfolders automatically.
2. **Run the merge.** Activate your Python environment. Replace `12345` with the full batch’s cluster ID. If you used a different run name, change `runs`. Adjust the expected counts if you changed the job settings.

   ```bash
   source venv/bin/activate
   cluster=12345
   runs=output/generalised_mc_toy
   python snewpdag/data/merge_poisson_mc.py "$runs/cluster_$cluster" \
     --output "$runs/summary_$cluster" --expected-jobs 200 --expected-trials 1000
   ```

3. **Check the message and open the summary.** `Merged 200 jobs: 1000/1000 successful trials` means all the expected jobs were included and every trial gave a result. The two `--expected` options check the archive count and **requested** trials, so check the successful count separately. If an archive is missing, check the queue or job history and the matching `.err` file in `logs/`. The merger also rejects duplicate seeds and incompatible settings, such as different sky grids.

4. **Take the summary with you.** Look under `output/<run_name>/summary_<ID>/`. If you merged on Oxford, copy just this folder to your computer. If the job archives are already on your computer, run the same merge command there using their local path. Add `--no-plots` if you only want numerical files.

## G. Read the results

1. **Start with `summary.json`.** It reports the job count, requested and successful trial counts, and measured coverage at nominal 68.27%, 90%, and 95%. Coverage uses trials with a valid true-pixel score. The merger keeps unsuccessful trials in the table and reports them separately.
2. **Open the plots and tables that answer your question.**

   | File | What to look for |
   | --- | --- |
   | `true_cl_histogram.png` | How often the injected pixel got a high or low confidence score. The dashed line is the continuous, calibrated reference. |
   | `probability_summary.png` | The mean sky map. Pixel weights sum to 1 in each trial, and each successful trial contributes equally across jobs. |
   | `best_pixel_counts.png` | How often each pixel won. Ties share one trial’s count. |
   | `true_cl_values.csv` | One row per trial with its job seed, trial ID, and true-pixel score. Failed trials have a blank score. |
   | `skymap.csv` | One row per sky pixel with its mean weight and best-fit count. |
   | `merged_results.npz` | The combined arrays for further analysis in Python. |

3. **Check what the confidence score means.** In one trial, compare the normalized likelihood weight $P_p$ of a candidate pixel with the best weight $P_{\mathrm{best}}$. The fit penalty is $T_p=-2\log(P_p/P_{\mathrm{best}})$. With the two-degree-of-freedom chi-square reference, the upper-tail score is $u_p=e^{-T_p/2}=P_p/P_{\mathrm{best}}$. A nominal 90% region keeps $u_p\ge 0.10$. If the true pixel passes that cutoff in 910 of 1,000 successful trials, the measured coverage is 91%.

   The grid and the smoothing make chi-square an approximation. When the true pixel wins, its score is exactly 1, so a spike at 1 means the fit often picks the correct **patch**. It does not give the exact direction or the probability that the source lies in that pixel.

**Optional: check the delays alone.** Run the [delay exporter](../snewpdag/data/export_detector_lags.py) with `python -m snewpdag.data.export_detector_lags --output output/detector_lags.csv` to see the geometric predictions without generating detector data.
