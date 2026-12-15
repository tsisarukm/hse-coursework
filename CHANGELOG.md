# Maintenance notes

## Portfolio organization — December 2026

Recovered coursework is arranged into five course directories. English README files describe the available implementation and requirements. Notebook outputs are cleared rather than presented as a fresh reproduction.

## Small execution corrections

- Autoencoder: initialize the `nn.Module` base class before assigning the encoder's child layers.
- DDPM: pass the complete image tensor to the training step. The custom dataset returns an image tensor rather than an `(image, label)` pair, so indexing `batch[0]` would select only one image.

These corrections do not establish new experiment scores. Models have not been retrained as part of portfolio preparation.
