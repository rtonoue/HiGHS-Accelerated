# HiGHS-Accelerated

HiGHS-Accelerated is an unofficial fork of [HiGHS 1.16.1](https://github.com/ERGO-Code/HiGHS/tree/ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da). It explores how much faster a mixed-integer linear program (MILP) can be solved by reducing repeated work in the solver and changing how parallel workers search the tree.

> **Experimental software.** AI agents implemented and reviewed the changes in this fork. The changes have not undergone human code review. We ran benchmarks and independently checked returned solutions against the original models. These checks cover specific cases and provide no guarantee of correctness or performance in production. Validate results on your own models before relying on them.

[Changes](#what-changed) · [Earlier results on 1.15.1](#single-thread-benchmark) · [Build](#build-the-experimental-cli) · [Run a comparison](#compare-two-builds) · [Licenses](#licenses-and-redistribution)

## Which version should I use?

| Revision | What it represents |
| --- | --- |
| `main` | Current CLI based on HiGHS 1.16.1 |
| [`ae2dc9ee9`](https://github.com/rtonoue/HiGHS-Accelerated/tree/ae2dc9ee986af5687dc9c0bf2759f3d5e8b558da) | Upstream HiGHS 1.16.1 baseline |
| [`e998a8b82`](https://github.com/rtonoue/HiGHS-Accelerated/tree/e998a8b82fc8733e6cacefda888a955c298ebf35) | Source tree identical to the one used for the 1.16.1 MIPLIB comparison on Azure |
| `04024d701` | Upstream HiGHS 1.15.1 baseline for both earlier snapshots |
| `accelerated-r412` | HiGHS 1.15.1 snapshot for the single-thread results below |
| `accelerated-r604` | HiGHS 1.15.1 snapshot with parallel search changes |

The R numbers identify development rounds on HiGHS 1.15.1. The [1.16.1 port](https://github.com/rtonoue/HiGHS-Accelerated/commit/3029d74295a1345cabc1b0f7ee2995340539c635) adapts the work through R604 to the new upstream code. A [follow-up commit](https://github.com/rtonoue/HiGHS-Accelerated/commit/e998a8b82fc8733e6cacefda888a955c298ebf35) fixes integer scaling, shifts of integer variables, cut scoring and rounding heuristics. To inspect the full solver changes, run `git diff ae2dc9ee9 e998a8b82`.

## What changed?

| Area | Example | Implementation |
| --- | --- | --- |
| Presolve | Skip row and column index remapping when presolve leaves both dimensions unchanged | [HPresolve.cpp](highs/presolve/HPresolve.cpp) |
| Dual simplex | Reuse initial steepest-edge weights when the basis factorization matches (R285) | [HSimplexNla.cpp](highs/simplex/HSimplexNla.cpp) |
| Sparse linear algebra | Start a lower triangular solve at the first relevant entry in a sparse column (R302) | [HFactor.cpp](highs/util/HFactor.cpp) |
| Cut generation | Avoid assembling the same path cut twice (R253) | [HighsPathSeparator.cpp](highs/mip/HighsPathSeparator.cpp) |
| Primal heuristics | Share feasible solutions from a concurrent conflict search during root LP solves (R510) | [async_stage.h](highs/async_stage.h), [live507.h](highs/live507.h) |
| Temporary primal search | Improve incumbents while the tree has spare capacity, then return the CPU to the tree workers | [HighsPrimalHelper.h](highs/mip/HighsPrimalHelper.h), [HighsPrimalWalk.h](highs/mip/HighsPrimalWalk.h) |
| Parallel search | Let workers claim work in lower-bound order within a batch (R538) and sleep when idle after processing a node (R604) | [lower_bound_order.h](highs/lower_bound_order.h), [HighsTaskExecutor.h](highs/parallel/HighsTaskExecutor.h) |

## Temporary primal search

This branch starts a separate helper for eligible minimization MIPs with **eight search workers**. It keeps the usual RINS and other main-search heuristics. The helper works on a private model and can cross infeasible points during local search. It can also repair continuous variables with a fixed-integer LP. On pure-integer models where improving moves consume row slack, it tries exchanges and uses reduced costs to choose groups of moves.

Only the coordinator can accept a candidate. It checks feasibility on the original model and passes the solution through the usual incumbent update. The helper supplies no dual bound. It stops at the first full batch of tree work or when the solve ends. A candidate already waiting at handoff can still be checked at the next query.

- Set `EARLYMIP_PRIMAL=0` to disable the helper or `EARLYMIP_PRIMAL=1` to try it with other parallel worker counts. It stays off for a single worker, sub-MIPs, simulated concurrency, an explicit objective cutoff, zero heuristic effort, a soft memory budget, and active user-solution or lazy-constraint callbacks.
- The helper uses one extra thread and a model copy. It can overlap the conflict-search thread. Timing can change the sequence of incumbents, even with a fixed seed.

In the **development harness**, we compared the same solver with and without the helper on 154 previously used models (98 mixed and 56 pure integer), three seeds each, eight physical cores and a 30-second limit. The 10-second shifted geometric mean, counting timeouts at the limit, fell from 11.276 to 10.849 seconds (3.79%). The number solved to tolerance rose from 301 to 304 out of 462. Among the 297 pairs solved by both, the geometric mean time fell 6.19%, with 144 faster, 7 tied and 146 slower. Individual models can regress. These results predate CLI integration and are separate from the Azure MIPLIB comparison.

## Single-thread benchmark

These results apply only to **R412 versus upstream HiGHS 1.15.1**. The separate MIPLIB comparison for 1.16.1 is in progress.

The original experiment covered 28 distinct development instances. Both executables ran on Windows 11 with an AMD Ryzen 9 7940HS, one thread, parallel search off and seed 0. The time limits were 5, 30 or 480 seconds.

| Outcome in both versions | Instances | Faster with R412 | Reduction in time |
| --- | ---: | ---: | ---: |
| Solved to the requested tolerance | 18 | 15 | **23.29%** to solve |
| Reached the time limit | 10 | 10 | **36.28%** to matching progress |

Among the 18 solved instances, the reduction was 15.86% on the 12 short tests and **36.24% on the other six**. All six improved. The three slowdowns on short tests were each under 1 ms on average.

For the ten timeouts, we compared the last matching progress record using processed nodes on seven instances and root LP iterations on three. The other displayed fields and restart count also had to match. The time to optimality remains unknown for these ten instances.

The 42 paired runs include repeats. For each instance we averaged the times separately for each solver, then divided the R412 time by the baseline time. Each reduction is one minus the geometric mean of those ratios, with no time offset. The table covers the original R412 experiment only.

## Build the experimental CLI

Use CMake and a C++17-capable GCC toolchain on x86-64. The following commands build the CLI from the current checkout. On Windows with MinGW, add `-G "MinGW Makefiles"` to the first command and use `build/bin/highs.exe` to run the solver.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DZLIB=OFF -DHIPO=OFF -DFAST_BUILD=ON -DEARLYMIP_SIMD=ON -DCMAKE_CXX_FLAGS="-march=x86-64 -mno-popcnt -mno-avx -mno-avx2 -ffp-contract=off -fno-fast-math" -DCMAKE_C_FLAGS="-march=x86-64 -mno-popcnt -mno-avx -mno-avx2 -ffp-contract=off -fno-fast-math"
cmake --build build --target highs-bin --parallel 4
build/bin/highs --version
```

Both the fork and the upstream CLI report version 1.16.1. Record `git rev-parse HEAD` alongside the solver log. The commands above disable compressed input. Use an uncompressed LP or MPS file.

## Compare two builds

From the repository root, try the [small example](check/instances/small_mip.mps) with `EARLYMIP_CDS` and `EARLYMIP_TREE_RINS` unset.

```sh
build/bin/highs --threads 1 --parallel off --random_seed 0 --time_limit 5 --solution_file example.sol check/instances/small_mip.mps
```

To compare the current checkout against upstream HiGHS 1.16.1, create a second source tree for the baseline.

```sh
git worktree add --detach ../highs-stock ae2dc9ee9
```

Run the build commands in `../highs-stock`, replacing `-DEARLYMIP_SIMD=ON` with `-DCOMPILER_SUPPORTS_POPCNT=OFF` to prevent upstream CMake from appending `-mpopcnt`. Use the same input, compiler, flags, seed and time limit for both executables. Run one solve at a time and save separate logs and solution files. Check feasibility and objective values against the original model. At a time limit, also compare the incumbent, dual bound and gap. The full development inputs and original benchmark executables are outside this repository.

## Compatibility and verification

- We tested the 1.16.1 x86-64 CLI on Windows and Linux. The Linux comparison uses GCC 13.3. Other toolchains, language bindings and intermediate commits remain unverified.
- R604 and `main` can change the search order. On eligible pure-integer models, parallel solves can launch an additional conflict-search thread. Set `EARLYMIP_CDS=0` to disable it. Set `EARLYMIP_TREE_RINS=1` to restore the usual post-branching RINS policy on binary models. Parallel timing can affect which incumbent arrives first.
- The CLI option `--mip_soft_memory_limit_mib` sets a sampled process memory budget for MIP solves. Memory use can exceed it between checks. Enabling a budget disables both auxiliary searches.

## Licenses and redistribution

HiGHS retains its [MIT license](LICENSE.txt). R604 and `main` also include [conflict-search code adapted from POPSO 0.19.0](highs/cds/src) by Marcin Polkowski under the [Apache License 2.0](highs/cds/LICENSE). Its [NOTICE](highs/cds/NOTICE) and modification notices are preserved. R412 predates this integration.

The licenses apply to their respective components. Disabling the helper at runtime leaves its code in the compiled solver. When redistributing a build, include the applicable license texts, copyright notices and attributions described in [Third-party notices](THIRD_PARTY_NOTICES.md). Check the contents of the distribution before shipping it.

The documentation and build badges below describe upstream HiGHS. Upstream packages do not include these changes.

---

# HiGHS - Linear optimization software

<!-- ![Build Status](https://github.com/ERGO-Code/HiGHS/actions/workflows/build.yml/badge.svg) -->

[![Build Status][fast_build_svg]][fast_build_link]
[![Build Status][linux_build_svg]][linux_build_link]
[![Build Status][macos_build_svg]][macos_build_link]
[![Build Status][windows_build_svg]][windows_build_link]
\
[![Conan Center](https://img.shields.io/conan/v/highs)](https://conan.io/center/recipes/highs)
\
[![PyPi](https://img.shields.io/pypi/v/highspy.svg)](https://pypi.python.org/pypi/highspy)
[![PyPi](https://img.shields.io/pypi/dm/highspy.svg)](https://pypi.python.org/pypi/highspy)
\
[![NuGet version](https://img.shields.io/nuget/v/Highs.Native.svg)](https://www.nuget.org/packages/Highs.Native)
[![NuGet download](https://img.shields.io/nuget/dt/Highs.Native.svg)](https://www.nuget.org/packages/Highs.Native)

[fast_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-fast.yml/badge.svg
[fast_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-fast.yml
[linux_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-linux.yml/badge.svg
[linux_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-linux.yml
[macos_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-macos.yml/badge.svg
[macos_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-macos.yml
[windows_build_svg]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-windows.yml/badge.svg
[windows_build_link]: https://github.com/ERGO-Code/HiGHS/actions/workflows/build-windows.yml

- [About HiGHS](#about-highs)
- [Documentation](#documentation)
- [Installation](#installation)
  - [Build from source using CMake](#build-from-source-using-cmake)
  - [Build with Meson*](#build-with-meson)
  - [Build with Nix*](#build-with-nix)
  - [Precompiled binaries](#precompiled-binaries)
- [Running HiGHS](#running-highs)
- [Interfaces](#interfaces)
  - [Python](#python)
  - [C](#c)
  - [CSharp](#csharp)
  - [Fortran](#fortran)
- [Reference](#reference)

<a id="about-highs"></a>

## About HiGHS

HiGHS is a high performance serial and parallel solver for large scale sparse
linear optimization problems of the form

$$ \min \quad \dfrac{1}{2}x^TQx + c^Tx \qquad \textrm{s.t.}~ \quad L \leq Ax \leq U; \quad l \leq x \leq u $$

where $Q$ must be positive semi-definite and, if $Q$ is zero, there may be a requirement that some of the variables take integer values. Thus HiGHS can solve linear programming (LP) problems, convex quadratic programming (QP) problems, and mixed integer programming (MIP) problems. It is mainly written in C++, but also has some C. It has been developed and tested on various Linux, MacOS and Windows installations. No third-party dependencies are required.

HiGHS has primal and dual revised simplex solvers, originally written by Qi Huangfu and further developed by Julian Hall. It also has an interior point solver for LP written by Lukas Schork, an active set solver for QP written by Michael Feldmeier, and a MIP solver written by Leona Gottwald. Other features have been added by Julian Hall and Ivet Galabova, who manages the software engineering of HiGHS and interfaces to C, C#, FORTRAN, Julia and Python.

Find out more about HiGHS at https://www.highs.dev.

Although HiGHS is freely available under the MIT license, we would be pleased to learn about users' experience and give advice via email sent to highsopt@gmail.com.

<a id="documentation"></a>

## Documentation

Documentation is available at https://ergo-code.github.io/HiGHS/.

<a id="installation"></a>

## Installation

<a id="build-from-source-using-cmake"></a>

### Build from source using CMake

HiGHS uses CMake as build system, and requires at least version 3.15. To generate build files in a new subdirectory called 'build', run:

```shell
    cmake -S . -B build
    cmake --build build
```
This installs the executable `bin/highs` and the library `lib/highs`.

To test whether the compilation was successful, change into the build directory and run

```shell
    ctest
```
More details on building with CMake can be found in `HiGHS/cmake/README.md`.

<a id="build-with-meson"></a>

#### Build with Meson

As an alternative, HiGHS can be installed using the `meson` build interface:
``` sh
meson setup bbdir -Dwith_tests=True
meson test -C bbdir
```
_The meson build files are provided by the community and are not officially supported by the HiGHS development team._ **If you use this method and encounter issues, please consider contributing fixes or updates by checking the [HiGHS Contribution Guide](https://github.com/ERGO-Code/HiGHS/blob/master/CONTRIBUTING.md).**

<a id="build-with-nix"></a>

#### Build with Nix

There is a nix flake that provides the `highs` binary:

```shell
nix run .
```

You can even run [without installing
anything](https://determinate.systems/posts/nix-run/), supposing you have
installed [nix](https://nixos.org/download.html):

```shell
nix run github:ERGO-Code/HiGHS
```

The nix flake also provides the python package:

```shell
nix build .#highspy
tree result/
```

And a devShell for testing it:

```shell
nix develop .#highspy
python
>>> import highspy
>>> highspy.Highs()
```

_The nix build files are provided by the community and are not officially supported by the HiGHS development team._

<a id="precompiled-binaries"></a>

### Precompiled binaries

Precompiled static binaries are available at https://github.com/ERGO-Code/HiGHS/releases.

Additionally, there is one package containing shared libraries for Windows x64.

The `*-mit` binary packages contain HiGHS and are MIT-licenced.
The `*-apache` binary packages contain HiGHS with HiPO and are Apache-licenced, due to the licensing of the dependencies of HiPO. For more information, see [THIRD_PARTY_NOTICES.md](https://github.com/ERGO-Code/HiGHS/blob/master/THIRD_PARTY_NOTICES.md).

If you have any questions or requests for more platforms and binaries, please get in touch with us at hello@highs.dev.

<a id="running-highs"></a>

## Running HiGHS

HiGHS can read MPS files and (CPLEX) LP files, and the following command
solves the model in `ml.mps`

```shell
    highs ml.mps
```
#### Command line options

When HiGHS is run from the command line, some fundamental option values may be
specified directly. Many more may be specified via a file. Formally, the usage
is:

```shell
$ bin/highs --help
usage:
      ./bin/highs [options] [file]

options:
      --model_file file          File of model to solve.
      --options_file file        File containing HiGHS options.
      --read_solution_file file  File of solution to read.
      --read_basis_file text     File of initial basis to read.
      --write_model_file text    File for writing out model.
      --solution_file text       File for writing out solution.
      --write_basis_file text    File for writing out final basis.
      --presolve text            Set presolve option to:
                                   "choose" * default
                                   "on"
                                   "off"
      --solver text              Set solver option to:
                                   "choose" * default
                                   "simplex"
                                   "ipm"
      --parallel text            Set parallel option to:
                                   "choose" * default
                                   "on"
                                   "off"
      --threads int              Set maximum number of threads to use:
                                 0: automatic * default
      --run_crossover text       Set run_crossover option to:
                                   "choose"
                                   "on" * default
                                   "off"
      --time_limit float         Run time limit (seconds - double).
      --random_seed int          Seed to initialize random number
                                 generation.
      --ranging text             Compute cost, bound, RHS and basic
                                 solution ranging:
                                   "on"
                                   "off" * default
  -v, --version                  Print version.
  -h, --help                     Print help.

```
For a full list of options, see the [options page](https://ergo-code.github.io/HiGHS/stable/options/definitions/) of the documentation website.

<a id="interfaces"></a>

## Interfaces

There are HiGHS interfaces for C, C#, FORTRAN, and Python in `HiGHS/highs/interfaces`, with example driver files in `HiGHS/examples/`. More on language and modelling interfaces can be found at https://ergo-code.github.io/HiGHS/stable/interfaces/other/.

We are happy to give a reasonable level of support via email sent to highsopt@gmail.com.

<a id="python"></a>

### Python

The python package `highspy` is a thin wrapper around HiGHS and is available on [PyPi](https://pypi.org/project/highspy/). It can be easily installed via `pip` by running

```shell
$ pip install highspy
```

Alternatively, `highspy` can be built from source.  Download the HiGHS source code and run

```shell
pip install .
```
from the root directory.

The python package `highspy` depends on the `numpy` package and `numpy` will be installed as well, if it is not already present.

The installation can be tested using the small example `HiGHS/examples/call_highs_from_python_highspy.py`.

The [Google Colab Example Notebook](https://colab.research.google.com/drive/1JmHF53OYfU-0Sp9bzLw-D2TQyRABSjHb?usp=sharing) also demonstrates how to call `highspy`.

To use HiPO in Python, the additional `highspy-extras` is required. It contains the HiPO dependencies and is Apache 2.0 licensed. It can be installed with

```shell
$ pip install highspy[extras]
```

For more details, see https://ergo-code.github.io/HiGHS/ at Interfaces -> Python -> HiPO in Python.

<a id="c"></a>

### C
The C API is in `HiGHS/highs/interfaces/highs_c_api.h`. It is included in the default build. For more details, check out the documentation website https://ergo-code.github.io/HiGHS/.

<a id="csharp"></a>

### CSharp

The nuget package Highs.Native is on https://www.nuget.org, at https://www.nuget.org/packages/Highs.Native/.

It can be added to your C# project with `dotnet`

```shell
dotnet add package Highs.Native --version 1.16.1
```

The nuget package contains runtime libraries for

* `win-x64`
* `win-x86`
* `linux-x64`
* `linux-arm64`
* `linux-arm`
* `macos-x64`
* `macos-arm64`

Details for building locally can be found in `nuget/README.md`.

<a id="fortran"></a>

### Fortran

The Fortran API is in `HiGHS/highs/interfaces/highs_fortran_api.f90`. It is *not* included in the default build. For more details, check out the documentation website https://ergo-code.github.io/HiGHS/.


<a id="reference"></a>

## Reference

If you use HiGHS in an academic context, please acknowledge this and cite the following article.

Parallelizing the dual revised simplex method
Q. Huangfu and J. A. J. Hall
Mathematical Programming Computation, 10 (1), 119-142, 2018.
DOI: [10.1007/s12532-017-0130-5](https://link.springer.com/article/10.1007/s12532-017-0130-5)
