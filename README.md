## A Dispersion-Domain Physics-Informed Neural Network for Joint Estimation of Young's Modulus and Plate Thickness from a Single Lamb-Wave Wavefield

## Group Info

- Mst Jannatul Ferdausi  
  - Email: [ferdausi@email.sc.edu]
- Mashal Shami  
  - Email: [mmshami@email.sc.edu]

## Project Summary/Abstract

This project estimates a plate's Young's modulus and thickness from one simulated Lamb-wave wavefield. The wavefield is converted into a frequency-wavenumber spectrum, where the S0 and A0 Lamb-wave modes appear as curves. Two small neural networks fit those curves while also following the Rayleigh-Lamb physics equations. The final method estimates both stiffness and thickness accurately when both modes are present, while correctly flagging thickness as unreliable when the A0 mode is missing.

## Problem Description

Lamb waves can be used to inspect a material without cutting or damaging it. However, estimating both material stiffness and plate thickness from a wave measurement is difficult because the two properties affect the wave pattern together.

### Motivation

- Non-destructive testing can help inspect plates used in engineering structures without damaging them.
- Stiffness and thickness both affect how Lamb waves travel through a plate.
- A physics-informed method can use known wave physics instead of relying only on a large labeled training dataset.

### Challenges

- The original time-space wavefield is highly oscillatory and difficult to fit directly.
- The S0 and A0 modes must be separated from noisy frequency-wavenumber data.
- Thickness cannot be estimated reliably when the A0 mode is not visible.

## Contribution

### [`Replication of existing work`], [`Extension of existing work`]

This project uses Rayleigh-Lamb wave physics and physics-informed neural networks for an inverse material-property estimation problem. Our main contribution is applying the method in the dispersion domain instead of directly modeling the full time-space wavefield.

- We extract S0 and A0 dispersion ridges from simulated Lamb-wave data.
- We jointly estimate Young's modulus and plate thickness using two small neural networks and the Rayleigh-Lamb equations.
- We test the method on noisy synthetic and independent analytical wavefields, including a case where thickness is correctly identified as unreliable because the A0 mode is absent.

## Dependencies

- Python 3.11 or newer
- NumPy
- SciPy
- Matplotlib
- uv

## Directory Structure

```text
.
├── final project code and data/
│   ├── lamb_pinn_inverse.py
│   ├── make_figures.py
│   ├── make_synthetic_wavefields.py
│   ├── dataset_labels_new.csv
│   ├── test_labels_pristine.csv
│   ├── test_results.csv
│   └── *.mat
├── presentations/
│   ├── Initial Project Proposal Presentation.pdf
│   ├── Partial Results Presentation.pdf
│   └── Final Presentation.pdf
├── README.md
├── references.bib
├── run.py
├── result.py
├── pyproject.toml
└── uv.lock
```

## How to Run

Clone the repository:

```bash
git clone https://github.com/CSE-Mashal/Machine-Learning-for-Young-Modulus-Identification.git
cd Machine-Learning-for-Young-Modulus-Identification
```

Install the required packages:

```bash
uv sync
```

Run the final test cases:

```bash
python run.py
```

This runs the dispersion-domain PINN on the wavefields listed in `test_labels_pristine.csv`. It saves predicted Young's modulus and thickness values in:

```text
final project code and data/test_results.csv
```

It also saves frequency-wavenumber plots in:

```text
final project code and data/figs_test/
```

Generate result figures:

```bash
python result.py
```

## Project Materials

- [Final project code and data](./final%20project%20code%20and%20data/)
- [Presentation PDFs](./presentations/)
- [Final video presentation](https://youtu.be/FYg7zqOakDI)
- [References](./references.bib)

## Demo

The final video presentation demonstrates the project goal, the dispersion-domain PINN method, the wavefield data, and the final Young's modulus and thickness estimates.

[Watch the project video on YouTube](https://youtu.be/FYg7zqOakDI)

## References

All BibTeX references used in this project are available in [references.bib](./references.bib).
