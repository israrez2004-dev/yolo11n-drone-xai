# First study

Results of `notebooks/01_first_study.ipynb`, kept for the record. **They are superseded by the files in the parent folder**, for three reasons:

- they use the original labels, without correcting the shift between the two views;
- they include only the block-mask variant of D-RISE (200 masks, nearest-neighbour upsampling), whose low pointing score is largely due to ties inside a block;
- they have no model-free control and no test with random weights.

The audit in `audit/` found that the images without drone are half as wide as the others and are probably crops.
