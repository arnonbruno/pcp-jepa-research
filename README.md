# State Estimation and Latent World Models under Contact-Triggered Dropout

This research asks how learned world models and explicit state estimators behave
when observations disappear during contact events in simulated continuous
control. The repository compares latent-space prediction, a classical extended
Kalman filter (EKF), a frozen-observation baseline and PANO, a physics-anchored
neural observer that predicts velocity and integrates it in observation space.

The implementations and recorded experiments are research artifacts. No
peer-reviewed publication or versioned paper artifact is identified in this
repository.

## Method

```mermaid
flowchart LR
    A[Environment state and contact] --> B[Contact-triggered observation dropout]
    B --> C[State estimator or latent predictor]
    C --> D[Control policy]
    D --> A
    D --> E[Returns and estimation diagnostics]
```

[`src/models/`](src/models/) contains PANO, JEPA variants and the EKF;
[`src/envs/`](src/envs/) implements contact-triggered dropout; and
[`experiments/`](experiments/) and [`results/`](results/) contain protocols and
recorded evidence. The models labeled RSSM and TOLD in the historical results
are simplified proxies, not official implementations of Dreamer or TD-MPC.

## Recorded multi-seed results

The following values are mean episode returns and 95% t intervals across five
seed-level means from [`results/neurips/aggregated_summary.json`](results/neurips/aggregated_summary.json).
They are preserved results, not new runs. The associated aggregation code is
[`aggregate_results.py`](aggregate_results.py).

| Environment | Method | Mean return | 95% interval |
| --- | --- | ---: | ---: |
| Hopper-v4 | Full-observation oracle | 1156.4 | [1108.6, 1204.3] |
| Hopper-v4 | Frozen observation | 428.9 | [370.1, 487.8] |
| Hopper-v4 | PANO | 1258.9 | [1158.9, 1358.8] |
| Walker2d-v4 | Full-observation oracle | 3754.0 | [3663.0, 3844.9] |
| Walker2d-v4 | Frozen observation | 1432.8 | [1303.5, 1562.0] |
| Walker2d-v4 | PANO | 1511.2 | [1270.6, 1751.8] |

Results vary by environment: PANO's Hopper result is substantially higher than
the frozen baseline in this recorded comparison, while its Walker2d estimate
is much closer to that baseline and below the full-observation oracle. The
repository also contains negative results and older experiments; these should
not be interpreted as universal claims about all world models. Overlap between
individual confidence intervals alone does not establish whether a difference
is statistically significant. The summary includes Welch tests; their assumptions,
seed pairing and multiple comparisons should be considered before drawing
strong conclusions.

## CPU smoke tests

The smoke environment pins the direct dependencies needed for model and
statistics tests. It does not pin the full experimental environment or all
transitive dependencies. The commands below use Python 3.10 on Linux:

```bash
git clone https://github.com/arnonbruno/pcp-jepa-research.git
cd pcp-jepa-research
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-smoke.txt
python -m pytest tests/test_models.py tests/test_stats.py -q
```

These tests exercise model components and statistical utilities; they do not
reproduce the MuJoCo results above. CI runs the same focused suite.

## Full experiments and limitations

The broader environment is described by [`requirements.txt`](requirements.txt)
and [`pyproject.toml`](pyproject.toml), but its versions are not yet locked or
verified from a clean environment. Full experiments require MuJoCo, Gymnasium,
Stable Baselines3 and pretrained policies, some downloaded from Hugging Face.
For example, after installing those dependencies, the main Hopper script accepts:

```bash
python experiments/phase6/hopper_pano.py --n-episodes 100 --seed 42 --results-dir /tmp/pcp-jepa-results
```

This full command has not yet been verified in a clean environment. Use a
separate output directory so that new runs do not overwrite recorded evidence;
`aggregate_results.py` writes to the tracked `results/neurips/` directory, so
run it only in a disposable copy when preserving the frozen summary matters.
The exact dependencies, pretrained-policy versions and hardware needed to
reproduce every historical result remain to be established.

## Citation and license

See [`CITATION.cff`](CITATION.cff) for repository citation metadata. A license has
not yet been established for this repository; contact the author before reuse.
