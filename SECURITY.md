# Security Policy

## Supported versions

Security fixes are made on `main` and included in the next release. Older releases are not patched.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately by either route:

- GitHub: the "Report a vulnerability" button under the repository's **Security** tab.
- Email: `ecazares3@miners.utep.edu`, with "DynaMat security" in the subject.

Include what you found, how to reproduce it, and the version or commit. You can expect an acknowledgement within 7 days. This is research software maintained by a small group, so fixes are best effort; we will tell you what we plan to do and credit you in the changelog unless you prefer otherwise.

## What the software does on your machine

This section exists so you can judge the attack surface without reading the code.

- **Network access.** A default install makes one kind of outbound request: the first ontology load downloads the QUDT unit vocabulary from `https://qudt.org` and caches it in the per-user cache directory. After that the application works offline. There is no telemetry, no update check and no account.
- **Optional data sync.** Off by default. When a user enables it (`dynamat --set-sync on`), the application runs the system `git` binary against the git remote already configured in the user's data folder. Credentials and TLS settings come from the user's own git configuration; the application never reads, stores or transmits secrets.
- **Files.** Data is written as plain Turtle (RDF) and CSV under a per-user data directory (`dynamat --show-paths` prints it). Machine-local settings live in a `paths.json` in the per-user config directory.
- **External programs.** The optional `sim` extra launches an LS-DYNA executable whose path the user configures explicitly. Nothing else is executed.
- **Saved models.** Calibration runs write PyTorch checkpoint files. Loading a checkpoint is equivalent to running code from its author, so only open calibration folders from sources you trust. The same caution applies to any data tree obtained from a third party.

## In scope

- Code execution, path traversal or file overwrite triggered by opening a crafted data file (TTL, CSV, checkpoint folder layout).
- SPARQL injection through user-supplied values. Queries are required to bind parameters, and CI enforces it, so a bypass is a bug.
- Leakage of data marked export-controlled into the syncable data tree.

## Out of scope

- Vulnerabilities in third-party dependencies with no DynaMat-specific impact; report those upstream.
- Problems that require an attacker to already control the user's account or git configuration.
