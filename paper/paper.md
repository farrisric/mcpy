---
title: 'mcpy: Canonical & Grand Canonical Monte Carlo for atomistic systems with machine-learning potentials'
tags:
  - Python
  - computational chemistry
  - materials science
  - Monte Carlo
  - grand canonical ensemble
  - machine-learning interatomic potentials
  - nanoparticles
  - heterogeneous catalysis
authors:
  - name: Riccardo Farris
    orcid: 0000-0002-8157-6786
    corresponding: true
    affiliation: "1, 2"
  - name: Emanuele Telari
    orcid: 0009-0009-3296-959X
    corresponding: true
    affiliation: 1
  - name: Konstantin M. Neyman
    orcid: 0000-0002-5242-5567
    affiliation: "1, 3"
  - name: Albert Bruix
    orcid: 0000-0003-2585-5542
    affiliation: 1
affiliations:
  - name: Institut de Química Teòrica i Computacional (IQTCUB), Universitat de Barcelona, Barcelona, Spain
    index: 1
  - name: LEITAT Technological Center, Terrassa, Spain
    index: 2
  - name: Institució Catalana de Recerca i Estudis Avançats (ICREA), Barcelona, Spain
    index: 3
date: 27 May 2026
bibliography: paper.bib
---

# Summary

`mcpy` is a Python package for Monte Carlo (MC) simulations of
atomistic systems (surfaces, nanoparticles, fluids, and bulk) at
controlled temperature, volume, and particle number or chemical potential. It is built on the Atomic Simulation
Environment (ASE) [@ase2017], so any ASE-compatible calculator can drive the
sampling: density-functional theory (DFT) codes, classical force fields, or
machine-learning interatomic potentials (MLIPs) such as MACE [@mace2022].
`mcpy` implements canonical and grand canonical ensembles, as well as replica-exchange approaches [@swendsen1986], in 
modular run loops and runs with or without local relaxation of trial
moves. Following the hybrid scheme of @senftle2014, insertions and deletions
can be relaxed locally before the acceptance test, which makes sampling
efficient in grand canonical ensemble simulations of densely packed metallic systems where rigid insertions would
almost always be rejected; relaxation can equally be switched off for standard
MC of fluids and other systems. The same loop runs on CPUs via MPI or on
GPUs through different backends such as NVIDIA Alchemi, which relaxes a batch of replicas in a
single evaluation. The package provides modular trial
moves (insertion, deletion, displacement, permutation (enabling chemical-ordering optimization in multi-component systems), shake, and short MD runs via Brownian/Langevin moves),
configurable cell geometries (periodic box, rectangular sub-slab, spherical
region around a nanoparticle, and user-defined cells), global optimization and
statistical sampling, together with post-processing utilities that turn raw ensembles into
surface and nanoparticle phase diagrams.

# Statement of need

Predicting the equilibrium structure and composition of surfaces and nanoparticles under
reactive atmospheres requires sampling over candidate structures and compositions (i.e. particle number) in the grand
canonical ensemble at near–first-principles accuracy. MLIPs now deliver
close-to-DFT accuracy at a small fraction of the cost, making large-scale grand canonical Monte Carlo (GCMC)
of realistic structures increasingly practical. Yet no open-source package
combines relaxation-coupled GCMC, replica exchange, an ASE-native MLIP backend,
and the cell geometries needed for finite nanoparticles in a single, modular workflow.

`mcpy`'s grand canonical simulations are aimed at computational chemists and materials scientists studying
heterogeneous catalysis, oxidation, and gas–surface equilibria, where the
stable composition, not just a fixed structure, is the quantity of interest.
Although it was developed for these applications, the grand canonical sampling
is agnostic to the level of theory or the targeted system: it runs on any system ASE can represent and any
ASE-compatible calculator, from molecular fluids to bulk solids. The same
workflow therefore extends well beyond the metallic surfaces and nanoparticles that
motivated it.

# State of the field

Several established codes perform Monte Carlo sampling of atomistic systems, but
each covers only part of the space `mcpy` targets. RASPA2 [@raspa2016] and its
recent C++ rewrite RASPA3 [@raspa3] are specialized for adsorption and diffusion
of molecules in nanoporous materials with classical force fields. DL_MONTE [@dlmonte2021] is a general-purpose Monte
Carlo code that supports GCMC of solids and fluids, but with classical
interaction models and its own input ecosystem rather than native integration
with MLIPs or ASE. LAMMPS [@lammps2022] provides a GCMC fix, parallel tempering,
and machine-learning pair styles, but it neither couples replica exchange to
grand canonical sampling nor exposes a relaxation-coupled GCMC in which an
arbitrary ASE calculator drives each acceptance test. ASE
itself [@ase2017] supplies the `Atoms` object and a unified calculator interface
spanning DFT codes, classical force fields, and MLIPs, but no grand canonical
ensemble built on top of it.

We built `mcpy` as a new package rather than extending any one of these because
the capabilities it unifies live in different ecosystems: the
calculator-agnostic accuracy of ASE, the grand canonical and replica-exchange
machinery of dedicated Monte Carlo codes, and the geometric flexibility needed
for finite nanoparticles. Adding MLIP-native, relaxation-coupled GCMC to RASPA2
or DL_MONTE would require reimplementing ASE's calculator abstraction, while
wrapping LAMMPS in a relaxation-coupled, ASE-native grand canonical loop with
free-volume cell geometries and *ab initio* thermodynamics post-processing would
reproduce much of `mcpy`'s MC design around an MD-centric engine. Building directly on ASE instead
lets `mcpy` inherit the entire ASE calculator ecosystem and contribute the
missing grand canonical layer. That layer is the package's distinct
contribution: ASE-native, MLIP-driven, relaxation-coupled GCMC with replica
exchange and nanoparticle/surface geometries.

# Software design

`mcpy` is organized around four extensible abstractions: *ensembles* that drive
the Monte Carlo loop (`GrandCanonicalEnsemble`, `CanonicalEnsemble`,
`ReplicaExchange`), *moves* that propose trial configurations (insertion,
deletion, displacement, permutation, shake, and Brownian), *cells* that define
the sampling region and estimate its free volume (periodic box, rectangular
sub-slab, spherical region around a nanoparticle, and user-defined cells), and
*calculators* that wrap ASE energy evaluations. This separation reflects the
central design choice: by expressing the physics through ASE's `Atoms` and
calculator interfaces, `mcpy` trades the raw speed of a monolithic, hand-tuned
Monte Carlo kernel for the ability to drive identical sampling code with any
ASE-compatible backend, from a DFT code to a MACE potential [@mace2022]. Because
the dominant cost in the target application is the energy evaluation rather than
the Monte Carlo bookkeeping, that trade-off is strongly favorable, and it lets a
researcher exchange accuracy for cost without rewriting the simulation.

The second design choice is an optional relaxation-coupled acceptance criterion.
Following the hybrid scheme of @senftle2014, each trial insertion or deletion can
be relaxed locally before the acceptance test. This adds cost
to each step, but in densely packed metallic surfaces and nanoparticles a rigid
insertion overlaps neighboring atoms and is almost always rejected; the local
relaxation is what makes grand canonical sampling converge at all for these
systems, so the per-step cost is the enabling trade-off rather than an overhead.
Because the relaxation is delegated to ASE, any of ASE's local-relaxation algorithms can be selected according to its suitability for the chosen system and level of theory.
Conversely, the relaxation step can be disabled entirely, recovering standard unbiased Metropolis Monte Carlo that samples the exact Boltzmann distribution, appropriate for fluids and other systems where rigid trial moves are readily accepted.

The third choice concerns ergodicity and parallelism. Replica exchange
[@swendsen1986] across temperatures or chemical potentials improves mixing, and
`mcpy` exposes two complementary parallelization paths: over MPI ranks on CPUs,
one replica per rank, or on a GPU through the NVIDIA Alchemi backend, which
relaxes a batch of replicas together in a single evaluation. The MPI path is
portable and dependency-light (`mpi4py` is optional); the GPU path trades that
portability for throughput on large systems where batched relaxation dominates.
Because the ensemble loop is decoupled from the calculator, the same
replica-exchange code runs under either path.

Finally, the modular loop is reused beyond equilibrium sampling: every ensemble
doubles as a basin-hopping global optimizer, emitting a running trajectory of
strictly improving (minimum-energy) configurations, and replica-exchange runs
additionally report the global minimum found across replicas. Compound moves
that perturb several atoms per trial make these basin-hopping escapes effective
in densely packed systems. Simulations log per-step energies, particle counts,
and per-move acceptance ratios, and write extended-XYZ trajectories alongside an
optional `minima` trajectory of strictly improving structures. The bundled
phase-diagram utilities map sampled ensembles onto *ab initio* thermodynamics
phase diagrams [@reuter2001], connecting the simulated chemical potential to
experimental temperature and partial pressure.

To validate the grand canonical sampling independently of any MLIP, we
reproduced two Lennard-Jones reference systems against LAMMPS [@lammps2022]
(\autoref{fig:validation}): a purely repulsive Lennard-Jones fluid in reduced units and real
argon in physical (eV) units.
Both codes ran the same potential, initial state, move mix, and number of trial moves, with four independently seeded runs per chemical potential.
The average particle number agrees within statistical error across both unit systems, including the sharp gas–liquid condensation of argon.
The script that produces the figure, `benchmark/lammps_lj_isotherms.py`, and the data behind it, `benchmark/lj_isotherms/lj_isotherms.csv`, are part of the repository.
Although `mcpy`
has so far been applied mainly to metal surfaces and nanoparticles, this
benchmark confirms that its grand canonical machinery is correct and general,
applicable to atomistic materials beyond the metallic systems that motivated
it.

![Validation of `mcpy`'s grand canonical sampling against LAMMPS [@lammps2022] for two Lennard-Jones reference systems.
(a) A purely repulsive Lennard-Jones fluid in reduced units ($T^*=1$).
(b) Argon in physical units ($T=87.79$ K) across the gas–liquid condensation.
Top: average particle number $\langle N \rangle$ versus chemical potential $\mu$ for `mcpy` (red) and LAMMPS (blue).
Bottom: the difference between the two codes, with error bars and a gray band of two combined standard errors over four independent runs per code.\label{fig:validation}](argon_lammps_validation.png)

# Research impact statement

`mcpy` was developed to study the equilibrium oxidation of metal nanoparticles
and surfaces under reactive atmospheres at near-DFT accuracy. The
replica-exchange GCMC workflow was built during doctoral research at the
Universitat de Barcelona [@farris2025thesis] and underpins a forthcoming manuscript on the oxidation
thermodynamics of silver nanoparticles, with further application to additional
catalytic metal/oxide systems. Simulations run with `mcpy` have contributed to
the group's grand canonical modeling of nanostructured catalysts under reaction
conditions, presented at recent international conferences on cluster science and
on machine learning for materials [@telari2026csi; @bruix2026ai4am].
\autoref{fig:phase} shows
two representative results from this workflow. Panel (a) is the hydrogenation phase diagram of a
201-atom PdAg nanoparticle, in which `mcpy` recovers the progressive hydrogen
loading of the particle as the chemical potential increases.
Panel (b) follows the oxidation of an alumina-supported Pd$_{55}$ nanoparticle, where the oxygen uptake of each replica levels off during the run. By coupling
MLIP-driven energetics with grand canonical sampling and *ab initio*
thermodynamics post-processing, `mcpy` predicts stable surface and nanoparticle
compositions as a function of temperature and chemical potential, quantities
that are otherwise inaccessible to fixed-composition relaxations. The package is
open-source, documented with worked examples covering GCMC, replica exchange,
and phase-diagram construction, and continuously tested across Python 3.11–3.13,
so that the published workflows can be reproduced and extended by other groups.

![(a) Hydrogenation phase diagram of a 201-atom palladium–silver nanoparticle
(Pd$_{151}$Ag$_{50}$) obtained with replica-exchange GCMC in `mcpy`, driven by
the small AGNESI MACE potential [@mace_foundation]. The free energy of formation $\Delta G$ (in eV) is
shown as a function of the hydrogen chemical potential $\Delta\mu_\mathrm{H}$.
The top axis converts $\Delta\mu_\mathrm{H}$ into $\log_{10}(p_{\mathrm{H}_2}/p_0)$ at $T = 300$ K with $p = p_0$ at $\Delta\mu_\mathrm{H} = 0$.
This neglects the standard chemical potential of H$_2$ at 300 K ($-0.159$ eV per H) and the H$_2$ zero-point energy ($+0.135$ eV per H), so the true pressures are about 0.8 decades higher than the axis shows.
The insets show some of
the most stable Pd$_{151}$Ag$_{50}$H$_z$ structures sampled for different
chemical-potential windows, from the bare particle at low $\mu_\mathrm{H}$ to a
hydrogen-loaded Pd$_{151}$Ag$_{50}$H$_{123}$ at high pressure, highlighting the change in chemical ordering induced by the increase in hydrogen coverage. The chemical
ordering of the bare Pd$_{151}$Ag$_{50}$ particle was first optimized with a
single basin-hopping run; hydrogenated
structures were then sampled by replica-exchange GCMC at hydrogen chemical
potentials from $\Delta\mu_\mathrm{H} = -1$ to $-0.35$ eV with six temperatures
per chemical-potential value, using H insertion, H deletion, and Pd-Ag swap moves.
The phase diagram evaluates the free energy of every sampled structure over the full $\Delta\mu_\mathrm{H}$ axis, so it extends beyond the sampled window.
(b) Evolution of the number of inserted oxygen atoms during a replica-exchange GCMC simulation of a Pd$_{55}$ fcc nanoparticle supported on an Al$_2$O$_3$ surface. The run consisted of 12 replicas with different temperatures at a fixed $\Delta\mu_\mathrm{O} = -0.5$ eV. The structural insets show representative configurations sampled along the trajectories of the different replicas. \label{fig:phase}](image.pdf)

# Acknowledgements

This work was supported by the Spanish/FEDER Ministerio de Ciencia, Innovación y Universidades (MICIU) [Grant Nos.
PID2021-128217NB-I00, MDM-2017-0767, CEX2021-001202-M, PID2022-140120OA-I00, and RYC2021-032281-I
(for A. B.)] as well as by the Generalitat de Catalunya [Grant No. 2021SGR00286]. R. F. thanks the Spanish MICIU
for an FPI PhD grant (MDM-2017-0767-20-2). R. F. further acknowledges his current research group for supporting the continuation and development of this work.

# AI usage disclosure

Claude (Opus) assisted with code refactoring, test scaffolding, packaging
configuration, and editing of the manuscript and documentation. All AI-assisted
outputs were reviewed, edited, and validated by the human authors, who designed
the overall code architecture and take full responsibility for the accuracy and
originality of the software and all submitted materials.

# References
