# Sparse Multi-Label Classification (spmlbl)

Herein we provide the code to reproduce our results for the paper:

[Taming the Sigmoid Bottleneck: Provably Argmaxable Sparse Multi-Label Classification](https://arxiv.org/abs/2310.10443)

# Installation

Below installation is for main library.

## Install Python Dependencies
```bash
python3.8 -m venv .env
source .env/bin/activate
# Adapt cuda in requirements to your use case
pip install -r requirements.txt
pip install -e .
# NOTE: For each specific dataset you may need to install more libraries
# See README.md file in each experiment section
```

## Set Environment Variables

```bash
# Avoid pytorch using too many threads
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Random seed - needed for exps
export SEED=0
# What device to run models on
export MLBL_DEVICE="cuda:0"
# Number of threads
export MLBL_NUM_PROC=10
```

## Install [Gurobi](https://www.gurobi.com/academia/academic-program-and-licenses/)

The linear programming algorithm that detects (un)argmaxable label assignments depends on Gurobi.
It requires a license, see link above.


## Run Tests

Tests require dependencies and Gurobi.

```bash
py.test tests
```

## Experiments

For each dataset, see the `README.md` file in the corresponding folder under experiments.

* [MIMIC-III](experiments/mimic/README.md)
* [BioASQ Task A](experiments/bioasq/README.md)
* [OpenImages v6](experiments/openimagesv6/README.md)

## Bibtex
```
@inproceedings{DBLP:conf/aaai/GrivasVL24,
  author       = {Andreas Grivas and
                  Antonio Vergari and
                  Adam Lopez},
  editor       = {Michael J. Wooldridge and
                  Jennifer G. Dy and
                  Sriraam Natarajan},
  title        = {Taming the Sigmoid Bottleneck: Provably Argmaxable Sparse Multi-Label
                  Classification},
  booktitle    = {Thirty-Eighth {AAAI} Conference on Artificial Intelligence, {AAAI}
                  2024, Thirty-Sixth Conference on Innovative Applications of Artificial
                  Intelligence, {IAAI} 2024, Fourteenth Symposium on Educational Advances
                  in Artificial Intelligence, {EAAI} 2024, February 20-27, 2024, Vancouver,
                  Canada},
  pages        = {12208--12216},
  publisher    = {{AAAI} Press},
  year         = {2024},
  url          = {https://doi.org/10.1609/aaai.v38i11.29110},
  doi          = {10.1609/AAAI.V38I11.29110},
  timestamp    = {Tue, 07 Jul 2026 13:39:26 +0200},
  biburl       = {https://dblp.org/rec/conf/aaai/GrivasVL24.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```
