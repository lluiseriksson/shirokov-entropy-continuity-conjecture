# Complete Resolution of Shirokov's Bounded-Energy and Relative-Entropy Conjectures for Continuity of the Von Neumann Entropy

**Author:** Lluis Eriksson  
**License:** MIT  

## Overview

This repository contains the complete, self-contained resolution of **M. E. Shirokov's Conjectures 1 and 2 (2012, `arXiv:1201.1093`)** and the equivalent basis-diagonal Shannon continuity conjecture for nonempty closed convex subsets of quantum states on any separable Hilbert space, together with a strengthened continuous-energy characterization (`Tr(H' rho)` continuous and bounded with `g(H') = 0`).

## Verification Layers

1. **Exact zero-float rational interval arithmetic** (`verify/verify_zero_float.py`): AST tuple `(0, 0, 0)`, certifying all rational identities, geometric series, transcendental enclosures, dyadic-shell witness closed forms, and digit-for-digit parity against `paper/main.tex`.
2. **60-digit precision cross-check** (`verify/hp_check.py`): Independent `mpmath` verification (`HP_ALL_PASS`).
3. **Adversarial test suite** (`tests/test_shirokov_conjecture.py`): Verified under `pytest -W error`.
4. **Pure `Init`-only Lean 4.36.0 mechanization** (`lean/ShirokovEntropy/Basic.lean`, `lean/AuditAxioms.lean`): Compiled with `-DwarningAsError=true`, zero `sorry`/`admit`/`native_decide`, all 17 audited theorems depending only on standard axioms in `{propext, Quot.sound}`.
5. **Manuscript** (`paper/main.tex`, `paper/main.pdf`): Clean `pdflatex` compilation with zero warnings, zero overfull/underfull hboxes, and zero textual dashes.

## Reproducing All Checks

```bash
python3 verify/verify_zero_float.py
python3 verify/hp_check.py
pytest -W error -v
cd lean && lake build && lake env lean -DwarningAsError=true AuditAxioms.lean
```
