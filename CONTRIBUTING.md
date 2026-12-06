# Contributing

Thanks for helping. This repository keeps the 2025 Intelligence Bound formalization reproducible. New Lean work on the Intelligence Bound happens in [Viridis Canon](https://github.com/jdhart81/viridis-canon), so larger changes usually belong there.

## Good first contributions

- Issues labelled [`good first issue`](https://github.com/jdhart81/intelligence-bound-lean/labels/good%20first%20issue) or [`help wanted`](https://github.com/jdhart81/intelligence-bound-lean/labels/help%20wanted).
- Tests that show a hypothesis is satisfiable (non-vacuity), so a theorem cannot hold only because its premises are contradictory.
- Clearer docstrings that state each result's hypotheses, at or below what Lean checks.

## Build and check

```bash
lake exe cache get                      # prebuilt Mathlib
lake build                              # every proof
lake env lean scripts/AxiomAudit.lean   # each result lists only propext, Classical.choice, Quot.sound
```

CI runs the same build and axiom audit on every pull request.

## Rules

- The toolchain is pinned (Lean `v4.24.0`, Mathlib `f897ebcf`). Do not bump either here; port to Viridis Canon instead.
- No `sorry` and no new axioms.
- Changing a headline theorem's statement changes what the repository claims. Update the README theorem map and the expected list in `scripts/check_axioms.py` in the same pull request, and say why.
- The physical Intelligence Bound is a conjecture. Keep wording at or below what Lean checks, and name the premise `SatisfiesLandauerLimit` wherever Theorem 1, Lemma 2 or the Data Wall is relayed.

## Pull requests

Open an issue first for anything beyond a small fix. Keep each pull request to one change, and describe what you ran. Contributions are accepted under the repository's [Apache 2.0 licence](LICENSE).

Agents working on the repository should also read [AGENTS.md](AGENTS.md).
