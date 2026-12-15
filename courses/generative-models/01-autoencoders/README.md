# Autoencoders and Representation-Based Distribution Comparison

Convolutional autoencoders on CIFAR-10 and Fréchet-distance comparisons in learned feature space.

## Files

- [solution.ipynb](solution.ipynb): assignment and submitted solution, with an English introduction.
- Companion Python modules, where available, are stored in the same folder.

## Running the work

Open Jupyter from this folder so relative imports and data paths resolve. The feature-distance exercise uses learned autoencoder representations; it should not be interpreted as standard Inception-feature FID. CIFAR-10 and Oxford-IIIT Pet are downloaded through torchvision. See CHANGELOG.md for the encoder initialization correction.

These are coursework experiments. The repository has been checked for notebook structure and Python syntax, but GPU training and external-data experiments have not been rerun. Original prompts and starter code are credited in the [provenance notes](../../../PROVENANCE.md).
