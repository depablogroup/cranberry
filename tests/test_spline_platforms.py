"""Exchange symmetry and CPU/CUDA parity for the colliding U110 bead pairs."""
from types import SimpleNamespace

import numpy as np
import openmm as mm
from openmm import unit
import pytest

from cranberry.forcefield import CranberryForceField, HIGH_RES_SPLINE_TYPES


PAIRS = [("P", "Y2"), ("Y2", "P"), ("S3", "Y1"), ("Y1", "S3")]
DISTANCES_NM = [0.4, 0.5, 0.6, 0.7, 0.8]


def _pair_energies(platform):
    # Two unbonded real beads keep exactly one production spline interaction.
    system = mm.System()
    system.addParticle(1)
    system.addParticle(1)
    data = SimpleNamespace(atom_names=list(PAIRS[0]), real_site_ids={0, 1}, bonds=[])
    CranberryForceField()._add_spline(system, data, base_idx_lim=3, periodic=False)
    force = system.getForce(0)
    context = mm.Context(system, mm.VerletIntegrator(0.001), platform)
    energies = {}
    for pair in PAIRS:
        for index, bead in enumerate(pair):
            force.setParticleParameters(index, [HIGH_RES_SPLINE_TYPES[bead]])
        force.updateParametersInContext(context)
        samples = []
        for distance in DISTANCES_NM:
            context.setPositions([[0, 0, 0], [distance, 0, 0]] * unit.nanometer)
            energy = context.getState(getEnergy=True).getPotentialEnergy()
            samples.append(energy.value_in_unit(unit.kilojoule_per_mole))
        energies[pair] = samples
    return energies


@pytest.fixture(scope="module")
def cpu():
    return _pair_energies(mm.Platform.getPlatformByName("CPU"))


@pytest.fixture(scope="module")
def cuda():
    platforms = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    if "CUDA" not in platforms:
        pytest.skip("OpenMM CUDA platform unavailable")
    return _pair_energies(mm.Platform.getPlatformByName("CUDA"))


@pytest.mark.parametrize("pair", PAIRS, ids=["P-Y2", "Y2-P", "S3-Y1", "Y1-S3"])
def test_spline_cpu_cuda_agree(cpu, cuda, pair):
    np.testing.assert_allclose(cpu[pair], cuda[pair], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("platform", ["cpu", "cuda"])
@pytest.mark.parametrize("pair", [("P", "Y2"), ("S3", "Y1")], ids=["P-Y2", "S3-Y1"])
def test_spline_pair_exchange(request, platform, pair):
    energies = request.getfixturevalue(platform)
    np.testing.assert_allclose(energies[pair], energies[pair[::-1]], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "pair, h5_indices",
    [(("P", "Y2"), (0, 11)), (("S3", "Y1"), (1, 10))],
    ids=["P-Y2", "S3-Y1"],
)
def test_spline_uses_model_curve(cpu, pair, h5_indices):
    # 0.60 nm is the fifth of the model's 11 equally spaced knots on [0, 1.5] nm.
    params = CranberryForceField()._params
    limits = params["spline_x_lim"][h5_indices]
    nodes = params["spline_y_nodes"][h5_indices]
    knots = np.linspace(*limits, len(nodes))
    assert knots[4] == pytest.approx(0.6)
    assert cpu[pair][DISTANCES_NM.index(0.6)] == pytest.approx(nodes[4], abs=1e-6)
