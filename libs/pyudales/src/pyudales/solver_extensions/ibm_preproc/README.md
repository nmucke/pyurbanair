# Linear-time facet matching for the IBM preprocessor

`manifest.json` pins upstream `tools/IBM/IBM_preproc_fortran/matchFacetsCells.f90`
at uDALES commit `b84916ac60cecd1da54dd09df76c15e30dcaabe9`.
`python_udgeom/ibm.py` copies the preprocessor sources into each run's own
directory, checks the SHA256 hashes, applies `matchFacetsCells.patch` and
compiles the copies; the submodule is never edited.

Upstream's facet-to-cell matching grows with the square of the domain area.
The patch removes three quadratic steps:

- **Point lookup.** Each facet section found its boundary point with
  `findloc(ismember_rows(fluid_IB_xyz, xyz))`, a scan of every boundary point.
  An index array `fluid_IB_loc(i,j,k)` holds the first matching row (0 if none),
  so the same row comes back in a constant-time lookup.
- **Appending.** `appendToThreadResults` copied each thread's four arrays to add
  one element. They now grow by doubling and carry their fill count.
- **Sorting.** `sortArraysByFacetId` was an insertion sort over the threads'
  interleaved results (`schedule(dynamic)`). It is now a stable bottom-up merge
  sort, so sections with the same facet keep their order.

The output files are byte-identical to upstream's. On a 896 x 768 x 32-cell
city geometry with 359k facets, upstream ran for more than 3 h in this step
without finishing.
