# Raw-data archive

Raw data are not duplicated in Git. The deposit-ready payload names, sizes,
and SHA-256 checksums are recorded in `zenodo/release_manifest.csv`. The
Zenodo DOI will be added here after the dataset record is published.

The deposit contains:

- complete BTC, NTB, BTB, and BBC reaction-condition tables;
- raw PXRD files and sample mapping;
- raw NTB, BTB, BTC, and BBC linker-exchange NMR files and acquisition
  metadata;
- raw Hf-BBC microscopy source files used in the publication;
- AIMNet2 structures, trajectories, logs, and model-member energies;
- sanitized automation-platform controller and hardware-source files; and
- a DOI-associated snapshot of the frozen processed publication inputs.

The compact processed tables tracked in `data/processed/` are sufficient to
run the current publication analysis without downloading the raw archive.
