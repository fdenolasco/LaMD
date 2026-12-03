# LaMD - Latent Modal Decomposition

## Overview
LaMD is a project that investigates the possibility of estimating *latent modal coordinates*, based a (random) excitation.

In classical Modal Decomposition and Expansion (MDE) we have, in the frequency domain, 

$$
\mathbf{Y}(s) \approx \sum_{i=1}^N \phi_i Q_i(s) = \Phi \mathbf{Q}(s)
$$

With $\mathbf{Q}(s)$ being estimated as $\hat{\mathbf{Q}}(s)$ through the Moore-Penrose pseudo-inverse, $^{\dagger}$:

$$
\hat{\boldsymbol{Q}}(s) = \left( \Phi_m^T \Phi_m \right)^{-1} \Phi_m^T \mathbf{Y_m}(s) = \Phi_m^{\dagger} \mathbf{Y_m}(s)
$$

We propose instead to learn a latent representation of $\mathbf{Q}$, *e.g.* through an autoencoder, such that is is a modal coordinate surface. As such, there is a function $f: \mathcal{P} \mapsto \mathcal{Q}$ that encodes:

$$
f: (\mathbf{p}, s) \mapsto \mathbf{{q}}(s)
$$

In this case, the decoder of the autoencoder is actually physical:

$$
    \mathbf{Y_m}(s) = \Phi_m \mathbf{z}(s) = (\Phi_m \circ f)(\mathbf{p},s)
$$

Which leads to, in the expansion step to:

$$
\mathbf{Y_e}(s) = \Phi_e \hat{f}(\mathbf{p},s)
$$

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/lamd_dark.png">
    <img src="figures/lamd.png" alt="LaMD overview" width="80%">
  </picture>
</p>

## Key Research Objectives
- VS formulation in the frequency domain
- Analysis of 8-DOF system based on 2 measured locations
- Determine if modal coordinates are reflected in the latent embeddings
- Ascertain if latend modal decomposition inherently performs multi-band VS

## Technical Requirements
- Python >= 3.12
- Poetry > 2.0 for dependency management

## Dependencies
- python = ">=3.12"

## Installation
1. Ensure you have Poetry installed
2. Clone the repository
3. Install dependencies:
```bash
poetry install
```

## Authors
- Francisco de Nolasco (francisco.de.nolasco.santos@vub.be)

## License
Distributed under the MIT License. See LICENSE for more information.