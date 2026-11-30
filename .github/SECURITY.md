# Security

Please report a suspected vulnerability privately through the repository's [security advisory form](https://github.com/AM3GroupHub/ERStream/security/advisories/new), not in a public issue.

Only load checkpoints and source archives that you trust: loading a PyTorch checkpoint can execute code. The DPA4C-ER builder checks the SHA-256 of the DeePMD-kit source archive before it extracts and compiles it.
