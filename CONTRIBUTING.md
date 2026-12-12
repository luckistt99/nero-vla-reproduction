# Contributing

This repository contains development-stage project notes and tools. Issues and focused corrections are welcome.

For changes after publication:

1. State the failure mode and give a minimal offline reproducer.
2. Preserve input units and document any schema changes.
3. Add a focused synthetic regression test for meaningful behavior changes.
4. Run `python -m unittest discover -s tests -v` and the offline demo.
5. Keep datasets, credentials, host configuration and model checkpoints out of patches.

Report test environment, commands and observed outcomes. Separate source inspection, synthetic tests, recorded-data analysis, simulation and real-robot validation. Do not convert one type of evidence into another.

Changes must have a clear source and compatible redistribution terms. Original code and text use MIT; see docs/licensing.md for media and upstream scope.
