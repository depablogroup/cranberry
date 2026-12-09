# Review of the spline pair lookup

Prepared for public main at `9432346` on December 9, 2026.

## Proposed PR title

Fix order-dependent spline lookup for P–Y2 and S3–Y1

## Behavior and evidence

The original spline builder concatenated bead IDs to name functions. Both
`(1, 10)` and `(11, 0)` produced `U110`. The packed implementation on
main preserves the collision by copying the last registered entry over the
other entry before building the OpenMM table. Its result can depend on the
order in which the backend evaluates the two particles.

The branch removes that remapping. The packed force looks up the HDF5
nodes and limits using both type indices. Construction checks that the
nodes and limits agree in both orders. With the shipped alpha.1 model,
P–Y2 and Y2–P then use the original P–Y2 potential. S3–Y1 and Y1–S3 use
the original S3–Y1 potential. At the 0.6 nm knot the expected energies
are approximately −0.09130 and +0.33102 kJ/mol, respectively.

The production two-particle test exercises both pairs in both orders at
five distances from 0.4 through 0.8 nm. It checks CPU/CUDA agreement,
exchange symmetry, and the CPU result against the packaged knot value.
The full-molecule reference updates change the spline and total energies
for 157d, 1l2x, and 1zih. The 2ntCG baseline is unchanged.

## Compatibility and review decisions

- The HDF5 parameters themselves are unchanged. Running the corrected
  builder with the same model name can give different energies, forces,
  and trajectories for molecules with affected contacts. Record that
  behavior in the user-facing force-field or release notes before merge.
- The symmetry check covers the full HDF5 spline tables, including inactive
  entries. Review whether that matches the custom-file contract.
- Keep distinguishable curves in the regression fixture so a swap between
  P–Y2 and S3–Y1 remains detectable if future model parameters change.

## Validation

- `python -m pytest -q tests/test_energy.py tests/test_spline_platforms.py`
  gave 20 passes and six CUDA skips on the CPU host. Four cases changed one
  entry in one bead order and called `createSystem`: a P–Y2 energy node,
  either P–Y2 distance limit, or an inactive A2–G1 energy node. The branch
  raised the expected `ValueError` in each case. All four tests failed on
  the pre-fix builder at `9432346` because it accepted each input.
- On December 9, 2026, all ten cases in `tests/test_spline_platforms.py` passed
  in 4.46 seconds on an NVIDIA A100-SXM4-80GB with OpenMM 8.5.2. All four
  CPU/CUDA comparisons and both CUDA exchange-symmetry checks ran.
- `git diff --check` passed.
- Running the four new CPU exchange and HDF5-knot checks against untouched
  main gave two passes and two failures. Both failures involved S3–Y1.
  At 0.6 nm the affected order returned −0.09130 kJ/mol instead of the
  S3–Y1 HDF5 knot of +0.33102 kJ/mol. The same four checks passed on
  the branch.
- The Sphinx HTML build and publication privacy check passed locally.
- The full host suite passed 104 tests and skipped nine with the Slurm
  allocation ID unset. The three MPI tests then passed with the development
  environment's MPI launcher on PATH. The remaining six require CUDA.
  The REMD test run reported a NumPy binary-compatibility warning.
