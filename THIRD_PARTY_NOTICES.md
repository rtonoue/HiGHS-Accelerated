# Third Party Licenses and Acknowledgements

HiGHS is distributed under the [MIT license](LICENSE.txt). The components
below retain their own licenses and notices.

## Distribution checklist

- Preserve the HiGHS copyright and permission notice in [LICENSE.txt](LICENSE.txt).
- For a build that includes the POPSO code, ship [highs/cds/LICENSE](highs/cds/LICENSE)
  and [highs/cds/NOTICE](highs/cds/NOTICE) together. Retain attribution notices
  in source distributions and prominently mark files you change.
- Include the notices required by the other components in your build. For the
  CLI, these include the copyright, conditions and disclaimer at the top of
  [CLI11.hpp](extern/cli11/CLI11.hpp). The LP file reader also has its own
  [MIT notice](highs/io/filereaderlp/LICENSE).
- Check the final archive. Copying the executable alone omits license files.
  The inherited CPack configuration can produce an archive with a `-mit`
  suffix even when it contains POPSO code. The CMake install rules and
  Python packaging metadata do not automatically include the POPSO license
  and NOTICE.

## POPSO

The sources in [highs/cds/src](highs/cds/src) are adapted from POPSO
0.19.0, copyright 2026 Marcin Polkowski, distributed under the
[Apache License, Version 2.0](highs/cds/LICENSE). See [NOTICE](highs/cds/NOTICE).

The adaptation isolates the conflict search, propagation and linear feasibility
checks, uses a private namespace, fixes experimental settings to their defaults
and adds cancellation and work limits. Modified upstream files carry a notice.
The [adapter](highs/cds/cds.cpp) passes candidates to HiGHS for validation.
The POPSO code is linked into the solver even when the helper is disabled
at runtime or HiPO is turned off.

## amd

The source code in `/extern/amd` is distributed under the [BSD-3 license](https://opensource.org/license/bsd-3-clause)
at `/extern/amd/License.txt`.

It was originally developed by Timothy Davis.

The upstream source code is available at:

 * https://github.com/DrTimothyAldenDavis/SuiteSparse

To avoid compiling this code into HiGHS, use `-DHIPO=OFF` (the default value).

## cli

The source code in [extern/cli11/CLI11.hpp](extern/cli11/CLI11.hpp) is distributed under the terms printed at the top of that file.

The upstream source code is available at:

* https://github.com/CLIUtils/CLI11

CLI11 is only used to parse command line input for the HiGHS executable, so does not affect the license status of the HiGHS library or language interfaces to it.

## metis

The source code in `/extern/metis` is distributed under the [Apache 2.0 license](https://opensource.org/license/apache-2-0)
at `/extern/metis/LICENSE.txt`.

It was originally developed by George Karypis.

The upstream source code is available at:

 * https://github.com/KarypisLab/METIS
 * https://github.com/KarypisLab/GKlib

To avoid compiling this code into HiGHS, use `-DHIPO=OFF` (the default value).

## pdqsort

The source code in `/extern/pdqsort` is distributed under the [zlib license](https://opensource.org/license/zlib)
at `/extern/pdqsort/license.txt`.

It was originally developed by Orson Peters.

The upstream source code is available at:

 * https://github.com/orlp/pdqsort

## rcm

The source code in `/extern/rcm` is distributed under the [MIT license](https://opensource.org/license/MIT)
at `/extern/rcm/LICENSE`.

It was originally developed by Alan George, Joseph Liu, and John Burkardt.

The upstream source code is available at:

 * https://people.sc.fsu.edu/~jburkardt/cpp_src/rcm/rcm.html

To avoid compiling this code into HiGHS, use `-DHIPO=OFF` (the default value).

## zstr

The source code in `/extern/zstr` is distributed under the [MIT license](https://opensource.org/license/MIT)
at `/extern/zstr/LICENSE`.

It was originally developed by Matei David.

The upstream source code is available at:

 * https://github.com/mateidavid/zstr
