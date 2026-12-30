# Security Policy

## Reporting a vulnerability

Do not open a public issue for a security problem. Report it privately through [GitHub Security Advisories](https://github.com/lw-xiong/splat-gs/security/advisories/new) or email lwx.src@gmail.com.

Include the version, a reproduction, and the impact you expect. You should get a reply within 7 days.

## Scope

This repository holds research scripts, training code, the manuscript and recorded results. No service, network endpoint or hosted data is operated here.

- `docs/REPRODUCING.md` gives commands that train models and read dataset paths; review them before running on a machine you care about.
- `experiment/` scripts read run directories from the original workspace by absolute path; adjust paths before use.
- `code/` is a fork of graphdeco-inria/gaussian-splatting and compiles CUDA extensions; the usual rules for building untrusted native code apply.
