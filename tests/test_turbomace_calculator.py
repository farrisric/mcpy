"""TurboMACEFCalculator.

Opt-in, like the Alchemi tests: set ``MCPY_GPU_TESTS=1`` in an env with
``turbomace`` and ``mace-torch``. The gate is an environment variable and not
an import probe, because a torch import can SIGBUS
(see ``tests/test_ag111_gcmc_golden.py``). The tests also pass on the CPU.
"""
import importlib.util
import logging
import os
import pathlib

import numpy as np
import pytest
from ase import Atoms
from ase.build import fcc111
from ase.constraints import FixAtoms

CHECKPOINT = pathlib.Path(os.environ.get(
    'MCPY_TEST_CHECKPOINT',
    pathlib.Path.home() / '.cache/mace/macesmalldensityagnesistressmodel'))

pytestmark = pytest.mark.skipif(
    not os.environ.get('MCPY_GPU_TESTS') or not CHECKPOINT.exists()
    or importlib.util.find_spec('turbomace') is None,
    reason='set MCPY_GPU_TESTS=1, install turbomace and provide a MACE checkpoint')


def _fixed_ag_slab(seed=1):
    atoms = fcc111('Ag', size=(2, 2, 3), a=4.165, vacuum=6.0)
    atoms.rattle(0.1, seed=seed)
    atoms.set_constraint(FixAtoms(indices=range(4)))
    return atoms


@pytest.fixture(scope='module')
def device():
    import torch
    return os.environ.get('MCPY_TEST_DEVICE') or (
        'cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture(scope='module')
def tmace(tmp_path_factory):
    from turbomace.export import export_model_file
    path = tmp_path_factory.mktemp('tmace') / 'model.tmace'
    export_model_file(str(CHECKPOINT)).save(str(path))
    return path


def test_single_point_matches_mace_torch(tmace, device):
    from mace.calculators import MACECalculator
    from mcpy.calculators import TurboMACEFCalculator
    calc = TurboMACEFCalculator(tmace, steps=0, device=device, precision='fp64')
    slab = _fixed_ag_slab()
    start = slab.positions.copy()
    e = calc.get_potential_energy(slab)
    assert np.array_equal(slab.positions, start)
    assert calc.last_relax_steps == 0
    ref = slab.copy()
    ref.calc = MACECalculator(model_paths=str(CHECKPOINT), device='cpu',
                              default_dtype='float64')
    assert e == pytest.approx(ref.get_potential_energy(), abs=1e-4)
    with pytest.raises(ValueError, match='turbomace-export'):
        TurboMACEFCalculator(CHECKPOINT)


def test_failed_relaxation_raises(tmace, device):
    # A failed relaxation comes back unrelaxed with a NaN energy; it must
    # raise and never reach the acceptance rule, nor move the atoms.
    from types import SimpleNamespace
    from mcpy.calculators import TurboMACEFCalculator
    calc = TurboMACEFCalculator(tmace, steps=50, device=device, precision='fp64')
    bad = _fixed_ag_slab()
    bad.positions[5, 0] = np.nan  # TurboMACE rejects it before relaxing
    with pytest.raises(RuntimeError, match='nonfinite'):
        calc.get_potential_energy(bad)
    # Non-finite forces mid-run or a device OOM: no real input triggers
    # those reliably, so fake the result TurboMACE returns for them.
    slabs = [_fixed_ag_slab(1), _fixed_ag_slab(2)]
    start = [s.positions.copy() for s in slabs]
    ok = SimpleNamespace(failed=False, converged=True, steps=3, energy=-1.0,
                         atoms=slabs[0].copy())
    failed = SimpleNamespace(failed=True, converged=False, steps=7,
                             energy=float('nan'), atoms=slabs[1].copy())
    calc._relaxation = SimpleNamespace(run=lambda *a, **kw: [ok, failed])
    with pytest.raises(RuntimeError, match='failed for 1/2'):
        calc.get_potential_energies(slabs)
    for s, p in zip(slabs, start):
        assert np.array_equal(s.positions, p)


def test_batched_relax_matches_single_and_holds_fixed(tmace, device, caplog):
    from mcpy.calculators import TurboMACEFCalculator
    calc = TurboMACEFCalculator(tmace, steps=300, device=device, precision='fp64')
    slabs = [_fixed_ag_slab(seed) for seed in (1, 2, 3)]
    fixed0 = [s.positions[:4].copy() for s in slabs]
    e_start = TurboMACEFCalculator(calc.model, steps=0).get_potential_energies(
        [s.copy() for s in slabs])
    singles = [s.copy() for s in slabs]
    e_single = [calc.get_potential_energy(s) for s in singles]
    e_batch = calc.get_potential_energies([Atoms()] + slabs, chunk_size=2)
    assert e_batch[0] == 0.0
    np.testing.assert_allclose(e_batch[1:], e_single, rtol=0, atol=1e-6)
    assert np.all(e_batch[1:] < e_start)
    assert calc.last_relax_steps > 0
    for s, single, f0 in zip(slabs, singles, fixed0):
        np.testing.assert_allclose(s.positions, single.positions, rtol=0, atol=1e-5)
        assert np.array_equal(s.positions[:4], f0)
    # A converged structure takes no step and keeps its positions.
    relaxed = slabs[0].positions.copy()
    calc.get_potential_energy(slabs[0])
    assert calc.last_relax_steps == 0
    assert np.array_equal(slabs[0].positions, relaxed)
    # The step cap logs a warning that names the optimizer.
    capped = TurboMACEFCalculator(calc.model, steps=1, fmax=1e-6, optimizer='fire')
    with caplog.at_level(logging.WARNING, logger='mcpy.calculators'):
        capped.get_potential_energy(_fixed_ag_slab())
    assert any('1-step fire cap' in r.getMessage() for r in caplog.records)
