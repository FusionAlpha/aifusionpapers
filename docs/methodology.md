# Workflow: from problem to auditable artifact

## Six-step process

| Step | Input | Action | Output | Gate |
|---:|---|---|---|---|
| 1 | Domain direction | Expert locates a "testable, explicit-criteria" problem | Problem statement | Does the problem have a falsifiable criterion? |
| 2 | Problem statement | Decompose into modeling / algorithm / validation sub-goals | Task graph | Can each sub-goal be verified independently? |
| 3 | Task graph | AI performs analytic derivation and algorithm design | Equations and scheme | Are dimensions, limits, and symmetries self-consistent? |
| 4 | Equations and scheme | AI implements numerical code and produces figures and data | Runnable code + figures | Do convergence / benchmark comparisons pass? |
| 5 | All artifacts | AI writes the English manuscript | TeX source + PDF | Do the manuscript numbers match code output? |
| 6 | Manuscript | Human spot-checks key derivations and conclusions | Publish or feed back | Do conclusions exceed the evidence? |

If step 6 fails, return to step 3. Several research lines in this experiment went through that loop — evidence the process works, not evidence of failure.

## Role split

| Role | Responsible for | Not responsible for |
|---|---|---|
| Human expert | Topic selection, criterion setting, spot-checking key derivations, conclusion boundaries | Writing code line by line; drafting every section |
| AI model | Expanding derivations, implementing code, numerical experiments, English writing | Judging problem value; deciding when to stop |
| Workflow | Task decomposition, state tracking, failure feedback, artifact archiving | Physical judgment |

## Quality gates

1. **Analytic consistency**: dimensions agree, limiting behavior is reasonable, symmetries are intact.
2. **Numerical credibility**: grid convergence, benchmark-code comparison, stable parameter scans.
3. **Figure–text consistency**: every number in the manuscript is traceable to `data/` or `results_summary*.txt`.
4. **Explicit boundaries**: each conclusion states its applicability conditions and known failure regions.
5. **Negative results kept**: opposing trends, insufficient accuracy, and unproven conclusions are written down as-is.

## How failures feed back

Typical feedback cases from this experiment:

- `mgk0d`: 5.8% error on the circular benchmark, but opposite trends to MGK1D in shaped plasmas → labeled as a model boundary, not hidden.
- `mh2dfrc`: high fusion power outside the core, but grid sensitivity unresolved and no sustained confinement → written explicitly as a limitation.
- `stellaxis`: the design favored by second-order theory loses its advantage at finite radius → recorded as a theory applicability boundary.
- `gssolution`: equation residual alone cannot assert boundary accuracy → independent field-line tracing added as a cross-check.

## Transferability

**Replicable**: task decomposition granularity, artifact packaging, figure–data traceability, negative-result retention, six quality gates.

**Not directly replicable**: expert taste in topic selection, criterion setting, and the intuition for "what counts as wrong." This remains the bottleneck and the core precondition of the paradigm.

> In one line: a workflow amplifies expert cognition, but cannot replace it.
