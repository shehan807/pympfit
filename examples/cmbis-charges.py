import numpy as np

# From openff-recharge (dependency)
from openff.recharge.utilities.molecule import extract_conformers
from openff.toolkit.topology import Molecule

# From pympfit
from pympfit import CMBISSettings, generate_cmbis_charge_parameter


def main():
    settings = CMBISSettings(
        method="pbe0",
        basis="def2-SVP",
    )

    molecule: Molecule = Molecule.from_mapped_smiles(
        "[C:1]([H:5])([H:6])([H:8])[C:2]([H:7])([H:9])[O:3][H:4]"
    )
    molecule.generate_conformers(n_conformers=1)
    [conformer] = extract_conformers(molecule)

    # cMBIS constrains the atomic charges to reproduce the molecular dipole
    # exactly, unlike plain MBIS charges which tend to overpolarize it.
    parameter = generate_cmbis_charge_parameter(
        molecule, conformer, settings, minimize=True
    )

    from openff.units.elements import SYMBOLS

    print(f"SMILES       : {parameter.smiles}")
    print(f"cMBIS charges: {np.round(parameter.value, 4)}")
    print(f"sum          : {np.sum(parameter.value):+.4f}")
    print("\nAtom-by-atom cMBIS charges:")
    for i, atom in enumerate(molecule.atoms):
        element = SYMBOLS[atom.atomic_number]
        print(f"Atom {i} ({element}): {parameter.value[i]:.4f}")


if __name__ == "__main__":
    main()
