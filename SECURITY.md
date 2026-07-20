# Security policy

## Supported versions

Security fixes are made on the latest released minor version and the default
development branch. Older development snapshots are not supported.

## Reporting a vulnerability

Use the repository host's private security-advisory feature when available.
Otherwise, contact the repository maintainer privately before opening a public
issue. Include the affected version, a minimal reproduction, and the expected
impact. Do not attach licensed body models, checkpoints, datasets, or fitted
motion archives to a report.

## Untrusted files

Treat body-model files, learned checkpoints, NumPy archives, YAML profiles, and
source datasets as untrusted input unless they came from a source you verified.
This project loads its own NPZ outputs with `allow_pickle=False` and loads
supported VPoser state dictionaries in weights-only mode. The third-party
`smplx` package may still deserialize licensed model files using Python pickle;
only use model files obtained from the official provider and never run the CLI
on an untrusted model directory.
