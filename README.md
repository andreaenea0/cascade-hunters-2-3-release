# Cascade Hunters · Can the spectra identify the Hamiltonian?

This directory reproduces the scored task on the **15 December replacement**. The estimator reads three arrays per case. The names are attached only after inference. The archive has code, calibration constants and aggregate fingerprints. All input arrays come from the [official release](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/tree/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc).

## Run on a clean machine

Tested with Linux x86-64, Python 3.12.16 and curl. Start inside the extracted folder. Use a new local directory for the data, with room for roughly 350 MB of inputs and temporary files, in addition to the Python environment.

~~~sh
sha256sum --quiet -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -I -B tests.py
.venv/bin/python -I -B run.py --fetch cache --split test --out test.csv
~~~

The last command checks the pinned public catalogue, retrieves the 87 IPT files and 720 signal files, then writes the seven-column CSV. It never requests test answers, current arrays, per-case metadata or any experimental file. It never uploads anything. Pass `--workers 1` for serialized downloads. A repeat run checks existing bytes. Different contents at the destination trigger an error. For storage errors, start in a fresh cache.

For an offline run replace `--fetch cache` by `--source /path/to/dataset`. Pass the root that contains `pseudo/test` and `theory/ipt`. Use `--theory /path/to/second/dataset` to take the latter from a separate verified copy. Ordinary files and the canonical relative links in a Hugging Face cache at `datasets--omniscale-ai--cascade-hunters/snapshots/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc` work. Links must terminate directly at the expected content-addressed regular file under that repository's own `blobs`. Directory links, indirect links, other stores and stale signals fail. Use paths without parent traversal and put the output outside the input root.

## Check the result

~~~sh
.venv/bin/python -I -B run.py --fetch cache --split dev --out dev.csv --score-dev
sha256sum test.csv dev.csv
~~~

| Split | Rows | Expected SHA-256 for the archived environment |
| --- | ---: | --- |
| Test | 240 | `504288c15d372ac5ae355d6e6f53ebf46566282e97acfadfe6f705206333de39` |
| Development | 60 | `c18e2c52f82a580ae5287987a7ee0717faba0d598bb339fb1949ce2b0c43d9a1` |

Both CSVs use CRLF, including the final line. The official development split yields 20/20 exact at each level, weighted near 1.000, with 2/60 nominal fit flags. The [starter](https://github.com/omniscale-ai/cascade-hunters/tree/8939a6f1ddae4e637b2b1c8d1a9452294f72674d) gives 19, 15 and 17 near hits out of 20, or .8333. A near hit needs the same w₀/w₁, angle within .02° and dielectric within 1. Weights for easy, medium and hard are 1, 2 and 3. The test checksum establishes reproducibility. Only the organizers can score this split.

## Method

The instrument can move a cascade. A quadratic gate calibration, a tilt in the energy origin and smearing can make two Hamiltonians look similar. We therefore fit the instrument separately for each shortlisted theory.

1. For a first calibration, reflect log conductance in both bias and filling. Minimize the fraction of odd power after removing shared row and column effects. This exploits particle–hole symmetry of the simulated library.
2. Search 86 theory points over lever arm, energy shear and two orbital mixtures. Use normalized, smoothed square-root traces. Carry the six leading candidates into the profile fit.
3. For each, fit eight nuisance parameters. These are gate center, lever arm, gate curvature, bias zero, shear, energy variance, c weight and filling width. The theory is `A_f + r A_c`. Gaussian filling probabilities are integrated across native nearest-sample cells to respect discontinuities. The calculation uses a five-cell local approximation. Project out per-column gains and a common quadratic log transmission. Use a pseudo-Huber loss with analytic derivatives and up to six damped Gauss–Newton iterations. The lowest profiled loss wins.
4. Divide each shortlisted loss by the best loss floored at 1e-12. For the finite prediction set keep ratios up to 1.338780096630237. Other candidates have infinite score. Each optional sigma is half the largest displacement in that coordinate from the winner to a member of the set. A singleton has zero radius. These are discrete-set radii in the challenge format. They have no Gaussian interpretation.

The fixed threshold is the larger of the rank-609 thresholds from two earlier 640-map synthetic calibration streams, one nominal and one mixing neighboring spectra. The calibrated constants and their hashes ship here. Replaying inference does not regenerate the simulations. Coverage arguments require a future case exchangeable with its corresponding calibration stream. They do not cover a different solver or a real microscope. A separate fit diagnostic combines the best loss, odd fraction and separation. A low nominal rank can flag poor fits even when the predicted point happens to be correct.

The method was fixed before the replacement development answers were evaluated. No blind results were used to choose its settings. The seven-column ablation and physics studies do not vote on these predictions. Numerical optimization can depend on the platform. This replay uses the package versions in `requirements.txt` with numerical library threads set to one.

## Sources

See [official tasks and scoring](https://github.com/omniscale-ai/cascade-hunters#scoring), the [THF solver](https://github.com/omniscale-ai/tbg-ipt), [Rai, Crippa et al., Phys. Rev. X 14, 031045](https://doi.org/10.1103/PhysRevX.14.031045) and [Călugăru et al.](https://arxiv.org/abs/2303.03429). The dataset and its terms remain with the source authors and Omniscale AI. Source hash checks apply to this archive as distributed.
