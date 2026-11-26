# Grokking, network width and compute budget

Code for our DA4022 course project. We train one-hidden-layer MLPs and one-layer transformers of different widths on (a + b) mod 97, with 10 seeds per width, and record when each run memorizes the training set and when it generalizes.

## Files

- `grok.py`: data, models, optimizer, training loop and the list of experiment jobs
- `run_jobs.py`: runs the jobs from the command line
- `tests.py`: checks the data, the batched training, checkpoint resume and the FLOP formula
- `data/`: logs of the 22 jobs (220 runs) used in the report: `config.json`, `history.csv` (metrics every 50 steps) and `summary.csv` (one row per run)

## Running

```
pip install -r requirements.txt
python tests.py
python run_jobs.py main_add
python run_jobs.py rq2_long
python run_jobs.py rq2_mlp_widths
python run_jobs.py rq2_tf_wide
```

`python run_jobs.py` without a group runs all four in order. Results are written to `results/runs/<job_id>/` (use `--root` to change this). Jobs save a checkpoint every 2,000 steps, so if a run is interrupted, running the same command again resumes it. `python run_jobs.py --status` shows how many jobs are finished.

On Google Colab, upload `grok.py` and `run_jobs.py` (or clone the repository), select a GPU runtime and run `!python run_jobs.py`.

The tests take about 1 to 2 minutes on a CPU. All four groups take about 10 hours on a Colab T4 GPU. `rq2_long` repeats four `main_add` jobs (transformer widths 16, 24, 32 and MLP width 128) with a longer step limit; its first 200,000 steps are identical to `main_add`, and `data/` keeps the longer version.
