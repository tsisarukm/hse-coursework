# Denoising Diffusion Models

A DDPM implementation with a U-Net noise predictor, forward noising, reverse sampling and an image-generation training loop.

## Files

- [solution.ipynb](solution.ipynb): assignment and submitted solution, with an English introduction.
- Companion Python modules, where available, are stored in the same folder.

## Running the work

Open Jupyter from this folder so relative imports and data paths resolve. Requires CelebA and the included local dataset helper. See CHANGELOG.md for the correction to image-batch handling. Previously saved weights are not included; outputs were cleared and no new training run is claimed.

These are coursework experiments. The repository has been checked for notebook structure and Python syntax, but GPU training and external-data experiments have not been rerun. Original prompts and starter code are credited in the [provenance notes](../../../PROVENANCE.md).
