# Contributing

This repository publishes **interim research artifacts**. The most useful contribution is verification, not promotion.

## What we want

| Contribution | How |
|---|---|
| Derivation check | Open an issue with equation numbers, the step in question, and the correction |
| Reproduction | Run an entry point from [reproducibility](docs/reproducibility.md); report environment, command, output, and mismatches |
| Numerical audit | Compare against a benchmark code or independent implementation; report the delta |
| Reference check | Flag missing, incorrect, or misattributed citations |
| Documentation | Fix broken links, clarify paths, add a per-study README |

## Rules

1. **No unverified breakthrough claims.** Do not add superlatives without evidence.
2. **Keep artifacts intact.** Do not rewrite derivations or code inside `Dec2026/` without an issue indicating the specific error.
3. **Trace every number.** Any figure in a manuscript should map to `data/`, `results_summary*.txt`, or a named script.
4. **Preserve negative results.** If a model fails or a trend reverses, keep the finding and label it.
5. **Separate speed from correctness.** A result produced quickly is still unverified.

## Pull request checklist

- [ ] Issue referenced (or created first for non-trivial changes)
- [ ] Scope limited to one study or one documentation area
- [ ] Changes described in `CHANGELOG.md` under `Unreleased`
- [ ] Links, paths, and figure references checked
- [ ] No research artifact deleted or silently replaced

## Reporting a problem

Use the issue templates:

- **Reproduction problem** — command, environment, expected vs actual output.
- **Derivation / claim review** — manuscript, page or equation, specific objection.

## Scope

We do not accept contributions that require proprietary data, unavailable codes, or access to a fusion device. Keep checks reproducible from this repository alone.

---

By contributing you agree that your contribution is licensed under the same terms as the repository. See [LICENSE](LICENSE).
