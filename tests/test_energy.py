import numpy as np
import pytest
import openmm as mm
from openmm import unit

import cranberry.forcefield as forcefield_module
from cranberry.data import data_path
from cranberry.energy import compute_energy
from cranberry.energy_decomposition import present_force_group_names
from cranberry.forcefield import (
    FUSED_STACKING_FORCE_NAME,
    HIGH_RES_SPLINE_TYPES,
    STACKING_SCALE_PARAMETERS,
    CranberryForceField,
)
from openmm import app


# Historical baseline generated with the GPU workshop copy of OpenMM-CGRNA using
# run_rna.py --dry-run --post-run-reporting --use-pdb, pucker-mode all,
# base-form aniso, high-resolution spline, cranberry0.2.19.h5, and
# angle-scaling 0.1. For Cranberry, pucker includes legacy pucker + terminal_U3.
# Spline and total energies include the corrected direct, symmetric HDF5 lookup.
EXPECTED_ENERGIES = {
    "2ntCG_cg_vs_conect.pdb": {
        "total": 29.685498622276896,
        "bond": 17.462527361998394,
        "angle": 0.796891488925228,
        "dihedral": 3.693461288052711,
        "pucker": 12.793714162224834,
        "stacking35": -6.833475903545025e-22,
        "stacking55": 0.0,
        "stacking33": 0.0,
        "pairing": 0.0,
        "wca": 0.0,
        "spline": -5.061095678924274,
        "electrostatic": 0.0,
    },
    "157d_cg_vs_conect.pdb": {
        "total": -414.90265916205186,
        "bond": 73.61284323637926,
        "angle": 6.158542788801296,
        "dihedral": 99.65224273030286,
        "pucker": 37.62409940584949,
        "stacking35": -143.2802892279098,
        "stacking55": -47.81499746159594,
        "stacking33": -9.893400525737245e-46,
        "pairing": -310.6757454248722,
        "wca": 130.9731436211584,
        "spline": -271.94197915400105,
        "electrostatic": 10.789480323835647,
    },
    "1l2x_cg_vs_conect.pdb": {
        "total": 849.8005763374342,
        "bond": 382.5820370565472,
        "angle": 13.606584351844113,
        "dihedral": 1089.5108475398738,
        "pucker": 60.898531981023496,
        "stacking35": -139.29861093076445,
        "stacking55": -71.99834779067059,
        "stacking33": -7.214988294378932e-32,
        "pairing": -283.6257210398419,
        "wca": 11.934818048272357,
        "spline": -232.2493731341104,
        "electrostatic": 18.43981025526036,
    },
    "1zih_cg_vs_conect.pdb": {
        "total": 167.7827378718659,
        "bond": 67.34505012462733,
        "angle": 5.919482619553215,
        "dihedral": 303.6612371036814,
        "pucker": 14.10139187935362,
        "stacking35": -91.12990724324229,
        "stacking55": -0.1550417822287445,
        "stacking33": -5.837238320588313e-40,
        "pairing": -141.79771719033235,
        "wca": 111.37827243358372,
        "spline": -105.14999021744157,
        "electrostatic": 3.609960144311606,
    },
}



def test_create_system_adds_named_forces():
    pdb = app.PDBFile(str(data_path("examples/2ntCG_cg_vs_conect.pdb")))
    system = CranberryForceField().createSystem(pdb.topology, positions=pdb.positions)
    names = {system.getForce(index).getName() for index in range(system.getNumForces())}
    assert {"bond", "angle", "dihedral", "pucker", "stacking", "pairing", "wca", "spline", "electrostatic"} <= names
    spline = next(force for force in (system.getForce(i) for i in range(system.getNumForces())) if force.getName() == "spline")
    assert spline.getNumTabulatedFunctions() == 3
    assert {spline.getTabulatedFunctionName(i) for i in range(3)} == {"U", "rmin", "rmax"}
    stacking = next(
        force
        for force in (
            system.getForce(i) for i in range(system.getNumForces())
        )
        if force.getName() == FUSED_STACKING_FORCE_NAME
    )
    global_parameters = {
        stacking.getGlobalParameterName(i)
        for i in range(stacking.getNumGlobalParameters())
    }
    assert global_parameters == set(STACKING_SCALE_PARAMETERS.values())


@pytest.mark.parametrize(
    "first,second,table,index",
    [
        pytest.param("P", "Y2", "spline_y_nodes", 4, id="energy-node"),
        pytest.param("P", "Y2", "spline_x_lim", 0, id="lower-limit"),
        pytest.param("P", "Y2", "spline_x_lim", 1, id="upper-limit"),
        pytest.param("A2", "G1", "spline_y_nodes", 4, id="inactive-pair"),
    ],
)
def test_create_system_rejects_asymmetric_spline_input(first, second, table, index):
    pdb = app.PDBFile(str(data_path("examples/2ntCG_cg_vs_conect.pdb")))
    ff = CranberryForceField()
    ff._params[table][HIGH_RES_SPLINE_TYPES[first], HIGH_RES_SPLINE_TYPES[second], index] += 0.001

    with pytest.raises(ValueError, match="both orders of each bead pair"):
        ff.createSystem(pdb.topology, enabled_forces=["spline"])


def test_periodic_pucker_is_invariant_to_base_site_imaging():
    pdb = app.PDBFile(str(data_path("examples/1l2x_cg_vs_conect.pdb")))
    system = CranberryForceField().createSystem(
        pdb.topology,
        positions=pdb.positions,
        enabled_forces=["bond", "pucker"],
        periodic=True,
        box_padding=2.0 * unit.nanometer,
    )
    force = next(force for force in system.getForces() if force.getName() == "pucker")
    assert not force.usesPeriodicBoundaryConditions()

    context = mm.Context(
        system,
        mm.VerletIntegrator(1 * unit.femtosecond),
        mm.Platform.getPlatformByName("Reference"),
    )
    positions_nm = np.asarray(pdb.positions.value_in_unit(unit.nanometer))
    # Put the intact molecule across a box face. OpenMMTools then images
    # disconnected base groups separately if the connectivity is missing.
    shifted_positions = (positions_nm - np.array([1.1, 0.0, 0.0])) * unit.nanometer
    context.setPositions(shifted_positions)
    reference_energy = context.getState(getEnergy=True).getPotentialEnergy()

    imaged_state = context.getState(getPositions=True, enforcePeriodicBox=True)
    context.setPositions(imaged_state.getPositions())
    imaged_energy = context.getState(getEnergy=True).getPotentialEnergy()

    assert len(context.getMolecules()) == 1
    assert len(context.getMolecules()[0]) == pdb.topology.getNumAtoms()

    assert imaged_energy.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(
        reference_energy.value_in_unit(unit.kilojoule_per_mole), abs=1e-9
    )
    del context


def test_pairing_uses_parallel_compound_pairs_for_small_systems():
    pdb = app.PDBFile(str(data_path("examples/1l2x_cg_vs_conect.pdb")))
    system = CranberryForceField().createSystem(
        pdb.topology, positions=pdb.positions, enabled_forces=["pairing"]
    )
    pairing_forces = [
        system.getForce(index)
        for index in range(system.getNumForces())
        if system.getForce(index).getName() == "pairing"
    ]

    assert len(pairing_forces) == 1
    pairing = pairing_forces[0]
    assert isinstance(pairing, mm.CustomCompoundBondForce)
    assert pairing.getNumParticlesPerBond() == 6
    assert pairing.getNumBonds() == 336
    assert pairing.getNumPerBondParameters() == 6 * 14


def test_large_pairing_systems_retain_neighbor_list_fallback(monkeypatch):
    monkeypatch.setattr(forcefield_module, "_PAIRING_COMPOUND_MAX_BONDS", 0)
    pdb = app.PDBFile(str(data_path("examples/1l2x_cg_vs_conect.pdb")))
    system = CranberryForceField().createSystem(
        pdb.topology, positions=pdb.positions, enabled_forces=["pairing"]
    )
    pairing_forces = [
        system.getForce(index)
        for index in range(system.getNumForces())
        if system.getForce(index).getName() == "pairing"
    ]

    assert len(pairing_forces) == 4
    assert all(isinstance(force, mm.CustomHbondForce) for force in pairing_forces)
    assert all(
        force.getNumPerAcceptorParameters() >= 14
        for force in pairing_forces
    )


def test_single_one_slot_pairing_channel_uses_hbond_path():
    pdb = app.PDBFile(str(data_path("examples/rU40_cg_vs_conect.pdb")))
    system = CranberryForceField().createSystem(
        pdb.topology, positions=pdb.positions, enabled_forces=["pairing"]
    )
    pairing_forces = [
        force for force in system.getForces() if force.getName() == "pairing"
    ]

    assert len(pairing_forces) == 1
    assert isinstance(pairing_forces[0], mm.CustomHbondForce)


@pytest.mark.parametrize("periodic", [False, True])
def test_compound_pairing_matches_fallback_energy_and_forces(
    monkeypatch, periodic
):
    pdb = app.PDBFile(str(data_path("examples/1l2x_cg_vs_conect.pdb")))
    compound = CranberryForceField().createSystem(
        pdb.topology,
        positions=pdb.positions,
        enabled_forces=["pairing"],
        periodic=periodic,
    )
    monkeypatch.setattr(forcefield_module, "_PAIRING_COMPOUND_MAX_BONDS", 0)
    fallback = CranberryForceField().createSystem(
        pdb.topology,
        positions=pdb.positions,
        enabled_forces=["pairing"],
        periodic=periodic,
    )
    coordinates = np.asarray(
        pdb.positions.value_in_unit(unit.nanometer)
    )
    positions = (
        coordinates
        + np.random.default_rng(20260809).normal(
            0.0, 0.002, coordinates.shape
        )
    ) * unit.nanometer

    results = []
    for system in (compound, fallback):
        context = mm.Context(
            system,
            mm.VerletIntegrator(1 * unit.femtosecond),
            mm.Platform.getPlatformByName("CPU"),
        )
        context.setPositions(positions)
        context.computeVirtualSites()
        state = context.getState(getEnergy=True, getForces=True)
        results.append(
            (
                state.getPotentialEnergy().value_in_unit(
                    unit.kilojoule_per_mole
                ),
                state.getForces(asNumpy=True).value_in_unit(
                    unit.kilojoule_per_mole / unit.nanometer
                ),
            )
        )
        del context

    assert results[0][0] == pytest.approx(results[1][0], abs=1e-10)
    np.testing.assert_allclose(
        results[0][1], results[1][1], rtol=0.0, atol=1e-10
    )


def test_fused_stacking_preserves_enabled_component_selection():
    pdb = app.PDBFile(str(data_path("examples/1l2x_cg_vs_conect.pdb")))
    system = CranberryForceField().createSystem(
        pdb.topology,
        positions=pdb.positions,
        enabled_forces=["stacking55"],
    )
    stacking = next(
        force
        for force in (
            system.getForce(i) for i in range(system.getNumForces())
        )
        if force.getName() == FUSED_STACKING_FORCE_NAME
    )

    assert present_force_group_names(system) == ["stacking55"]
    assert stacking.getNumGlobalParameters() == 1
    assert (
        stacking.getGlobalParameterName(0)
        == STACKING_SCALE_PARAMETERS["stacking55"]
    )


@pytest.mark.parametrize("filename,expected", EXPECTED_ENERGIES.items())
def test_energy_regression_cpu(filename, expected):
    report = compute_energy(data_path(f"examples/{filename}"), platform="CPU")
    values = report.as_kj_per_mol()
    for name, value in expected.items():
        assert values[name] == pytest.approx(value, abs=1e-6)
