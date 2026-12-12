"""MACE on the TurboMACE engine, with batched GPU relaxation.

`TurboMACE <https://github.com/SMTG-Bham/TurboMACE>`_ is a C++/CUDA engine
for trained MACE models. It reads a ``.tmace`` file, which
``turbomace-export model.model -o model.tmace`` writes once from a mace-torch
checkpoint (``--head NAME`` keeps one head of a multihead model).

Optional: importing this module needs ``turbomace``.
"""
from __future__ import annotations

import logging
import os
from typing import List, Union

import numpy as np
import turbomace as tm
from ase import Atoms
from turbomace.relax import FIRE, FIRE2, LBFGS, NoCell, Relaxation

from ..utils.chunking import chunk_ranges

logger = logging.getLogger(__name__)

_OPTIMIZERS = {'lbfgs': LBFGS, 'fire': FIRE, 'fire2': FIRE2}


class TurboMACEFCalculator:
    """
    TurboMACE calculator that relaxes each structure, then returns its energy.

    The same contract as :class:`~mcpy.calculators.AlchemiFCalculator`:
    ``get_potential_energy`` and the batched ``get_potential_energies`` relax
    the structures in place at a fixed cell and return their energies.
    ``steps=0`` is a pure single point and does not move the atoms.

    Parameters
    ----------
    model : str | os.PathLike | turbomace.TurboMACE
        A ``.tmace`` file, or a loaded TurboMACE model to share between
        calculators.
    steps : int
        Maximum optimizer steps per structure. 0 is a pure single point.
    fmax : float
        Force convergence threshold in eV/Å.
    device : str
        'cuda' or 'cpu'. Used only when ``model`` is a path.
    precision : str
        'fp32' or 'fp64'. Used only when ``model`` is a path.
    optimizer : str
        'lbfgs' (default), 'fire' or 'fire2', with TurboMACE's default
        parameters (L-BFGS ``maxstep=0.2`` Å, as ASE and nvalchemi).
        The optimizers can end in different local minima, so do not mix
        results across optimizers.
    chunk_size : int | None
        Default sub-batch size for :meth:`get_potential_energies`. ``None``
        passes the whole list to TurboMACE, which sizes its own batches from
        the free device memory.
    head : str | None
        Head of a multihead ``.tmace`` file. ``None`` keeps the file's
        default head (TurboMACE warns on the GPU). Only with a path.
    """

    def __init__(
        self,
        model: Union[str, os.PathLike, 'tm.TurboMACE'],
        steps: int = 500,
        fmax: float = 0.05,
        device: str = 'cuda',
        precision: str = 'fp32',
        optimizer: str = 'lbfgs',
        chunk_size: int | None = None,
        head: str | None = None,
    ) -> None:
        if optimizer not in _OPTIMIZERS:
            raise ValueError(
                f'optimizer must be one of {list(_OPTIMIZERS)}, got {optimizer!r}')
        if isinstance(model, (str, os.PathLike)):
            path = os.fspath(model)
            if not os.path.exists(path):
                raise FileNotFoundError(f'TurboMACE model file not found: {path}')
            if not path.endswith('.tmace'):
                raise ValueError(
                    f'{path} is not a .tmace file. Export the mace-torch checkpoint '
                    f'once with: turbomace-export {path} -o model.tmace')
            extra = {} if head is None else {'head': head}
            model = tm.load(path, device=device, precision=precision, **extra)
        elif head is not None:
            raise ValueError('head= cannot be applied to a loaded TurboMACE model; '
                             'pass it to turbomace.load, or pass the .tmace path here.')
        self.model: tm.TurboMACE = model
        self.steps = steps
        self.fmax = fmax
        self.chunk_size = chunk_size
        self.optimizer_name = optimizer
        self.last_relax_steps = 0
        self.total_relax_steps = 0
        # constraints='auto' converts each structure's ASE constraints
        # (FixAtoms and more); an unsupported one raises ValueError.
        self._relaxation = Relaxation(model, optimizer=_OPTIMIZERS[optimizer](),
                                      cell=NoCell(), constraints='auto')

    def get_potential_energy(self, atoms: Atoms) -> float:
        """Energy of one structure, as a batch of one."""
        return float(self.get_potential_energies([atoms])[0])

    def get_potential_energies(
        self, atoms_list: List[Atoms], chunk_size: int | None = None
    ) -> np.ndarray:
        """Relax every structure (in place), then return the energies.

        ``chunk_size`` splits ``atoms_list`` into consecutive sub-batches of at
        most that many structures; ``None`` falls back to the instance
        ``chunk_size``. An empty structure (0 atoms) gets 0.0 and is not sent
        to the model. Returns energies in eV, shape ``(len(atoms_list),)``.
        """
        energies = np.zeros(len(atoms_list), dtype=np.float64)
        filled = [i for i, a in enumerate(atoms_list) if len(a)]
        self.last_relax_steps = 0
        if not filled:
            return energies
        todo = [atoms_list[i] for i in filled]
        cs = self.chunk_size if chunk_size is None else chunk_size
        energies[filled] = np.concatenate([
            self._evaluate_chunk(todo[start:stop])
            for start, stop in chunk_ranges(len(todo), cs)])
        return energies

    def _evaluate_chunk(self, chunk: List[Atoms]) -> np.ndarray:
        if self.steps == 0:
            out = self.model.compute(chunk, forces=False, stress=False)
            return np.atleast_1d(np.asarray(out['energy'], dtype=np.float64))

        results = self._relaxation.run(chunk, fmax=self.fmax, steps=self.steps)
        failed = [i for i, r in enumerate(results) if r.failed]
        if failed:
            # A failed structure comes back unrelaxed with a NaN energy; it
            # must not reach the acceptance rule.
            raise RuntimeError(
                f'TurboMACE relaxation failed for {len(failed)}/{len(chunk)} '
                'structure(s): non-finite energy or forces, or out of device memory')
        for atoms, r in zip(chunk, results):
            if r.steps:  # an unmoved structure keeps its own positions
                atoms.positions = r.atoms.positions
        n_steps = max(r.steps for r in results)
        self.last_relax_steps = max(self.last_relax_steps, n_steps)
        self.total_relax_steps += sum(r.steps for r in results)
        n_capped = sum(not r.converged for r in results)
        if n_capped:
            logger.warning('%d/%d structures reached the %d-step %s cap '
                           '(fmax=%.3g eV/A); their energies may be unconverged',
                           n_capped, len(chunk), self.steps, self.optimizer_name,
                           self.fmax)
        return np.array([r.energy for r in results], dtype=np.float64)
