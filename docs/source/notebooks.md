# Notebooks

These Jupyter notebooks show how to use `kinisi`. They cover the mean-squared displacement, diffusion coefficient and jump diffusion coefficient from a VASP Xdatcar file; ionic conductivity from an `MDAnalysis` universe; centre-of-mass diffusion of molecules from a DL_POLY trajectory read with [ASE](https://wiki.fysik.dtu.dk/ase/); Arrhenius behaviour from [`MDAnalysis` universes](https://userguide.mdanalysis.org/stable/universe.html); finite-size corrections with Yeh–Hummer analysis; comparisons with [`pymatgen`](https://pymatgen.org/addons#add-ons-for-analysis) and [MDAnalysis](https://docs.mdanalysis.org/stable/documentation_pages/analysis/msd.html); and how to handle a poorly conditioned covariance matrix.

The steps common to all of them, such as choosing `start_dt` and reading the results, are explained in [Working with results](./guide.md).

```{toctree}
---
maxdepth: 1
---

vasp_msd
vasp_d
vasp_dj
ase_COG
arrhenius_t
conductivity
yeh_hummer
pymatgen
mdanalysis
condition_number
```
