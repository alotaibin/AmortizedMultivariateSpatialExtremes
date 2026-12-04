# Data

The SST data are derived from the ESA SST CCI and C3S Level-4 reprocessed sea surface temperature product (1982–2024), distributed by the E.U. Copernicus Marine Service ([doi:10.48670/moi-00169](https://doi.org/10.48670/moi-00169)).

- **Xreal_biweekly_gonghuser_pad3000_PIXEL_WISE.npy.zip**
  Preprocessed biweekly block minima and maxima of SST anomalies over the central Arabian Sea, for the 88 tiles of 16 × 16 grid cells used in the paper. This file is stored with Git LFS (run `git lfs pull` after cloning).

- **Xreal_biweekly_gonghuser_pad3000_PIXEL_WISE_meta.npz.zip**
  Metadata for the preprocessed data (number of replicates, preprocessing settings and tile coordinates).

Unzip both files in this folder before running `application/inference_diagnostics.py`.

