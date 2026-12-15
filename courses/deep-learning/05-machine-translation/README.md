# Transformer Machine Translation

German-to-English translation with an encoder-decoder Transformer, label smoothing, learning-rate warmup, beam search and BLEU evaluation.

## Files

- [solution.ipynb](solution.ipynb): assignment and submitted solution, with an English introduction.
- Companion Python modules, where available, are stored in the same folder.

## Running the work

Open Jupyter from this folder so relative imports and data paths resolve. Requires `train.de-en.de`, `train.de-en.en`, `val.de-en.de`, `val.de-en.en` and `test1.de-en.de`. The notebook defines the model, vocabulary, training loop and decoding. Training checkpoints and the original competition data are not included.

These are coursework experiments. The repository has been checked for notebook structure and Python syntax, but GPU training and external-data experiments have not been rerun. Original prompts and starter code are credited in the [provenance notes](../../../PROVENANCE.md).
