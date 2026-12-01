# Detector-pair supernova localization: run menu

Pick what you want to do. All commands start from the repository root, where `README.md` is.

| I want to… | Go to |
| --- | --- |
| See which analysis nodes the workflow uses | [Analysis flowchart](#analysis-flowchart) |
| Set up Python and build the Poisson extension | [A. Set up Python](#a-set-up-python) |
| See the sky maps for one simulated burst | [B. Run one burst](#b-run-one-burst) |
| Run a few trials locally and check the outputs | [C. Run a small Monte Carlo](#c-run-a-small-monte-carlo) |
| Change the source, detector settings, or sky grid | [D. Change settings](#d-change-settings) |
| Submit a large batch on Oxford | [E. Submit a batch on Oxford](#e-submit-a-batch-on-oxford) |
| Combine jobs that have already finished | [F. Merge completed jobs](#f-merge-completed-jobs) |
| Understand the maps, lag pulls, and coverage | [G. Read the results](#g-read-the-results) |

**What the workflow does:** It simulates a burst in IceCube, Super-Kamiokande, SNO+, and JUNO. The [original Monte Carlo workflow](../snewpdag/data/poisson_config_mc_toy.csv) first estimates the delay for each of three pairs: **IceCube–Super-K**, **Super-K–SNO+**, and **Super-K–JUNO**. Then it checks which sky direction best matches those measured delays. Unlike the [four-detector likelihood workflow](generalised_poisson_menu.md), it does not score the four light curves jointly at each pixel.

## Analysis flowchart

The labels come from the [Monte Carlo configuration](../snewpdag/data/poisson_config_mc_toy.csv). The chart groups detector generation, the three pair-fit branches (shown as `*`), and the plot renderers.

```mermaid
flowchart TD
    control["Control (Pass)"] --> truth["SN-times (gen.TrueTimes)"]
    truth --> simulate["Simulate the four detectors"]
    simulate --> coarseScan["Coarse-scan"]
    coarseScan --> coarseSmooth["Smooth_Toy_*"]
    coarseSmooth --> coarseLike["Like_Toy_*"]
    coarseLike --> coarseCollect["Collect_Toy_*"]
    coarseCollect --> fineScan["Fine-scan_Toy_*"]
    fineScan --> fineSmooth["Fine-Smooth_Toy_*"]
    fineSmooth --> fineLike["Fine-Like_Toy_*"]
    fineLike --> fineCollect["Fine-Collect_Toy_*"]
    fineCollect --> delays["Dts_Toy_* (LikelihoodScanToDts)"]

    delays --> pointing["Point_Toy (DiffPointing)"]
    delays --> pulls["Raw and normalized pull accumulators"]
    pointing --> prob["Prob_Toy (Chi2Prob)"]
    prob --> probSum["ProbMap_Acc"]
    pointing --> counts["Point_Count"]
    pointing --> trueCl["TrueCL_Value (TrueDirectionCL)"]
    trueCl --> clHist["TrueCL_Hist"]
    trueCl --> clValues["TrueCL_Values"]
    clValues --> clTrials["TrueCL_Trials"]

    probSum --> jobPlots["Per-job plots"]
    counts --> jobPlots
    clHist --> jobPlots
    pulls --> jobPlots

    probSum --> output["MC_Output (MCOutput)"]
    counts --> output
    clTrials --> output
    pulls --> output
    output --> archive[("mc_results.npz")]
    archive --> merge["merge_poisson_mc.py"]
    merge --> summary(["Combined plots and tables"])
```

| Part of the chart | What the nodes do |
| --- | --- |
| Simulate the detector data | `SN-times` calculates the true arrival times. The generator nodes create an IceCube histogram and a time series for each other detector, then add background and signal. |
| Estimate each pair’s delay | `TimeLagGenerator` proposes delays on a coarse grid, then on a finer grid near the peak. `PairTimeSeriesToHist_Smoothing_Toy` aligns and smooths each pair; `PoissonLagLikelihood_v7` scores the alignment. `LikelihoodScanCollector` collects the scores and `LikelihoodScanToDts` returns the best delay and an estimated variance. |
| Fit the sky direction | `DiffPointing` waits for all three fitted delays and compares them with the predicted delays on the sky grid. The Monte Carlo configuration uses a diagonal lag covariance, treating the three fitted delays as uncorrelated for this step. The chart omits the two `ActionFilter` nodes that prevent duplicate reports. |
| Save the checks | `Prob_Toy` assigns normalized weights across the sky; `ProbMap_Acc` sums those weights, and `Point_Count` counts the best-fit pixels. `TrueCL_Value` records the confidence score at the simulated true pixel. Six pull histograms check the delay fits. `MC_Output` saves the arrays for later merging. |

## A. Set up Python

1. **Get the workflow files.** Use a checkout with the sample launchers, configurations, and [model files](../models/). Open a terminal at the repository root. This workflow also needs CMake and a C++17 compiler.
2. **Activate or create an environment.** For a new environment on macOS or Linux with Python 3.12 installed:

   ```bash
   python3.12 -m venv venv
   source venv/bin/activate
   python -m pip install numpy==1.26.4 scipy==1.17.1 astropy==7.2.0 \
     healpy==1.19.0 matplotlib==3.10.9
   ```

3. **Build the Poisson recursion extension.** Run these commands with the same Python environment you will use for the analysis. On Oxford, build it on Linux in the shared checkout instead of copying a Mac build.

   ```bash
   cmake -S snewpdag/plugins -B snewpdag/plugins/build \
     -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(command -v python)"
   cmake --build snewpdag/plugins/build --config Release
   python -c 'from snewpdag.plugins import _recursion_integral; print("Poisson extension loaded")'
   ```

## B. Run one burst

1. **Run the [Monte Carlo launcher](../bash/command_poisson_config_mc_toy.sh) with one trial.** This uses the same model and pointing settings as the full batch.

   ```bash
   bash bash/command_poisson_config_mc_toy.sh 1 2000 pair_one_burst
   ```

2. **Open `output/poisson_config_mc_toy/pair_one_burst/`.** Start with the `ProbMap_Summary` PNG to see the sky map for this trial. The `Point_Count_Summary` PNG marks the best-fit patch or patches. One trial checks the workflow and cannot tell you whether the confidence regions are calibrated.

The separate [single-trial launcher](../bash/command_poisson_config_single_toy.sh) renders a full confidence map (`CLMap_Toy`) as well as a probability map. Its [configuration](../snewpdag/data/poisson_config_single_toy.csv) uses a different grid resolution and lag covariance setting, and its model paths are machine-specific. Use the one-trial command above to check the Monte Carlo settings.

## C. Run a small Monte Carlo

1. **Run two trials locally.** The arguments are trial count, initial seed, and run name. Here `5` is the seed.

   ```bash
   bash bash/command_poisson_config_mc_toy.sh 2 5 pair_mc_demo
   ```

2. **Check `output/poisson_config_mc_toy/pair_mc_demo/`.** Look for `mc_results.npz` and nine report plots: two sky maps, the true-direction confidence histogram, and six lag pull plots. The archive saves the trial scores, map sums, pull histograms, and run settings. Each trial draws from the same random stream in turn. Use a fresh run name to keep previous outputs.
3. **Optional: make the combined-style report for this local run.** This launcher writes its job plots and archive, but it does not run the merger automatically.

   ```bash
   run=output/poisson_config_mc_toy/pair_mc_demo
   python snewpdag/data/merge_poisson_mc.py "$run/mc_results.npz" \
     --output "${run}_summary" --expected-jobs 1 --expected-trials 2
   ```

## D. Change settings

1. **Try another sky grid.** Set `NSIDE` before the local command. The default `NSIDE=8` has 768 pixels; `NSIDE=16` has 3,072. Use a power of two. The launcher keeps the truth pixel, pointing grid, and map accumulators at the same resolution.

   ```bash
   NSIDE=16 bash bash/command_poisson_config_mc_toy.sh 2 5 pair_finer_grid
   ```

   Set `OUTPUT_DIR` before the command if you want an explicit destination.

2. **To change the simulation, edit the physical settings block in the [MC launcher](../bash/command_poisson_config_mc_toy.sh).** Change one setting at a time so you can see what made the difference.

   | Change | Setting |
   | --- | --- |
   | Source position or distance | `RA` and `DEC` in degrees, `DISTANCE` in kiloparsecs |
   | Light curve | `MODEL` and `CHANNEL`; check that the corresponding detector model files exist |
   | Signal counts, background rates, or sensitivities | `YIELD_*`, `BG_*`, or `SEN_*` for the detector you want to change |
   | Analysis window or time bin width | `WINDOW_START`, `WINDOW_STOP`, `WINDOW_SIZE`, and `BIN_WIDTH` (seconds). Keep `WINDOW_SIZE = WINDOW_STOP - WINDOW_START`. |
   | Smoothing width or range | `SIGMA_GND` and `IMPACT_RANGE` (seconds) |

   The IceCube input histogram has **3,000 time bins** set separately in the MC configuration’s `IC-new` row. This is independent of `NSIDE` and `BIN_WIDTH`. To compare localization methods on the same input, match the sky grid and simulation settings, including the IceCube input binning.

## E. Submit a batch on Oxford

1. **Prepare the shared checkout.** Build the extension and set up `venv/` on Oxford (see [A](#a-set-up-python)). In the [sample submit file](../condor_submission_files/poisson_config_mc_toy.submit), change `project_root` if needed. Set `number_of_jobs` and `trials_per_job` to control the batch size. The defaults are **200 jobs × 5 trials = 1,000 trials**.

   The [worker](../bash/run_poisson_config_mc_toy.sh) receives the process number, trial count, and cluster ID. It calls the Monte Carlo launcher and writes each job under `output/poisson_config_mc_toy/cluster_<ID>/job_<process>/`. The default seed is `2000 + process number`, so a full batch uses 2000–2199. To combine separate submissions with the same settings, first change the seed base in the worker so the batches do not reuse seeds.

   The sample submit file uses the launcher's default sky grid. To change that default for a batch, edit the `NSIDE` default in the MC launcher on Oxford. If a finer grid needs more memory, adjust `request_memory` in the submit file.

2. **Submit one job with one trial.**

   ```bash
   mkdir -p logs
   condor_submit -maxjobs 1 \
     -append "number_of_jobs = 1" -append "trials_per_job = 1" \
     condor_submission_files/poisson_config_mc_toy.submit
   ```

3. **Check the test.** Use the cluster ID Condor prints to find `job_0/mc_results.npz` and the matching error log in `logs/`.
4. **Submit the full batch.** Save the new cluster ID and keep the test result separate.

   ```bash
   condor_submit condor_submission_files/poisson_config_mc_toy.submit
   ```

## F. Merge completed jobs

1. **Find the full batch’s cluster folder.** Once all jobs have finished, point [merge_poisson_mc.py](../snewpdag/data/merge_poisson_mc.py) to that folder. It finds the `mc_results.npz` files automatically. Use one cluster folder so you do not include an earlier batch or the test job.
2. **Run the merge.** Replace `12345` with your full batch’s cluster ID. Adjust the two expected counts if you changed the submit settings.

   ```bash
   source venv/bin/activate
   cluster=12345
   runs=output/poisson_config_mc_toy
   python snewpdag/data/merge_poisson_mc.py "$runs/cluster_$cluster" \
     --output "$runs/summary_$cluster" --expected-jobs 200 --expected-trials 1000
   ```

3. **Check the output.** The expected counts verify the number of archives and **requested** trials. Check `summary.json` for the **successful** trial count. If an archive is missing, check the job’s log before trying again. The merger rejects incompatible settings and duplicate initial seeds.
4. **Open or copy the summary.** Find it under `output/poisson_config_mc_toy/summary_<ID>/`. You can merge on Oxford and download just this folder, or run the same command locally if the archives are already on your computer. Add `--no-plots` if you want only the data files.

## G. Read the results

1. **Start with `summary.json`.** It gives the requested and successful trial counts and the measured coverage at nominal 68.27%, 90%, and 95%. Coverage uses successful pointings only.
2. **Choose a plot or table.**

   | File | What to look for |
   | --- | --- |
   | `probability_summary.png`, `best_pixel_counts.png` | The mean probability map and how often each sky pixel won. Each successful trial contributes equally to the mean. |
   | `true_cl_histogram.png`, `coverage.png` | The true-pixel confidence scores and how often the nominal regions contain the truth. |
   | `pulls.png` | Two plots per detector pair: fitted delay minus true delay (seconds), then that difference divided by the estimated standard error. Pulls can be available even when the full pointing fails. |
   | `true_cl_values.csv`, `skymap.csv` | One row per trial and one row per sky pixel, respectively. Failed pointings have a blank confidence score. |
   | `pull_histograms.csv`, `pull_statistics.csv` | Bin edges, counts, and summary statistics for the lag pulls. |
   | `merged_results.npz`, `metadata.json` | Combined arrays and settings for further analysis. |

3. **Interpret the confidence score.** `DiffPointing` subtracts the minimum chi-square from the sky map. At the true pixel, the code evaluates $u=\Pr(\chi^2_2\ge\Delta\chi^2_{\mathrm{true}})=\exp(-\Delta\chi^2_{\mathrm{true}}/2)$. A nominal 90% region contains the true pixel when $u\ge0.10$. Count how often that happens across trials to measure coverage. The chi-square reference is an approximation, and the true pixel can score exactly 1 when it wins on the grid. The score is not the probability that the source lies in that pixel.

**Already have `merged_results.npz`?** Use [export_mc_csv.py](../snewpdag/data/export_mc_csv.py) to regenerate the CSV tables and metadata without remerging the individual archives. For example:

```bash
python snewpdag/data/export_mc_csv.py \
  output/poisson_config_mc_toy/summary_12345/merged_results.npz
```
