"""Sample CIA-DNA2 with BBM interface restraints and a cryo-EM density."""

import argparse
from pathlib import Path
from time import perf_counter

import IMP
import IMP.atom
import IMP.bayesianem.restraint
import IMP.bbm.restraints
import IMP.pmi.dof
import IMP.pmi.macros
import IMP.pmi.output
import IMP.pmi.restraints.stereochemistry
import IMP.pmi.tools
import IMP.pmi.topology
from matplotlib import colormaps


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "CIA-DNA2"
OUTPUT_DIR = ROOT / "output" / "CIA-DNA2"
PROTEINS = (
    ("ciao1", "A", "CIAO1_O76071.fasta"),
    ("cia2b", "B", "CIA2B_Q9Y3D0.fasta"),
    ("mms19", "C", "MMS19_Q96T76.fasta"),
    ("dna2", "D", "DNA2_P51530.fasta"),
)
INTERFACES = (
    ("ciao1", "cia2b"),
    ("cia2b", "mms19"),
    ("ciao1", "dna2"),
    ("mms19", "dna2"),
    ("cia2b", "dna2"),
)
DNA2_END = 1060
MAX_TRANSLATION = 2.0
MAX_ROTATION = 0.1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_num", type=int, help="Run number used in the output directory name")
    parser.add_argument("--parameter-dir", type=Path, default=DATA_DIR / "bbm_param",
                        help="Directory containing the five fitted BBM pickles.")
    args = parser.parse_args()

    reference_pdb = DATA_DIR / "bbm_param" / "reference" / "CIA_Reference_Complex_Dna2.pdb"
    if not reference_pdb.is_file():
        parser.error(f"Missing {reference_pdb}. Extract the example data first.")
    run_dir = OUTPUT_DIR / f"run_{args.model_num}"
    rex1_dir = run_dir / "REX1"
    rex1_dir.mkdir(parents=True, exist_ok=True)

    model = IMP.Model()
    system = IMP.pmi.topology.System(model)
    state = system.create_state()
    molecules = {}
    colors = colormaps["Set3"]

    for index, (name, chain, fasta) in enumerate(PROTEINS):
        sequences = IMP.pmi.topology.Sequences(str(DATA_DIR / "fasta" / fasta))
        molecule = state.create_molecule(name, sequence=sequences[name], chain_id=chain)
        molecule.add_structure(str(reference_pdb), chain_id=chain, offset=0, ca_only=True)
        if name == "dna2":
            residues = molecule[:DNA2_END]
            density_prefix = "dna2_idx_gmm"
        else:
            residues = molecule.get_atomic_residues()
            density_prefix = f"{name}_gmm"

        molecule.add_representation(
            residues,
            resolutions=[1, 10],
            color=colors(index)[:3],
            density_residues_per_component=10,
            density_prefix=str(run_dir / density_prefix),
            density_force_compute=True,
            density_voxel_size=5.0,
        )
        molecules[name] = molecule

    hierarchy = system.build()
    dof = IMP.pmi.dof.DegreesOfFreedom(model)
    for name, molecule in molecules.items():
        name_with_copy = IMP.pmi.get_molecule_name_and_copy(molecule.get_hierarchy())
        if name == "dna2":
            selection = {
                "molecule": name,
                "resolution": IMP.atom.ALL_RESOLUTIONS,
                "copy_index": 0,
                "residue_indexes": range(1, DNA2_END + 1),
            }
            beads = IMP.atom.Selection(hierarchy, **selection).get_selected_particles()
            densities = IMP.atom.Selection(
                hierarchy, representation_type=IMP.atom.DENSITIES, **selection
            ).get_selected_particles()
            dof.create_rigid_body(
                rigid_parts=beads + densities,
                max_trans=MAX_TRANSLATION,
                max_rot=MAX_ROTATION,
                nonrigid_max_trans=MAX_TRANSLATION,
                name=f"{name_with_copy}_rb0",
            )
        else:
            dof.create_rigid_body(
                rigid_parts=molecule,
                max_trans=MAX_TRANSLATION,
                max_rot=MAX_ROTATION,
                name=f"{name_with_copy}_rb",
            )

    output_objects = []
    for molecule in molecules.values():
        restraint = IMP.pmi.restraints.stereochemistry.ConnectivityRestraint(molecule)
        restraint.add_to_model()
        output_objects.append(restraint)

    for name1, name2 in INTERFACES:
        interface = f"{name1}_{name2}"
        params = IMP.bbm.restraints.GaussianVMFMixtureParameters.from_file(
            str(args.parameter_dir / f"{interface}_params.pkl")
        )
        restraint = IMP.bbm.restraints.GaussianVMFMixturePairRestraint(
            root_hier=hierarchy,
            selection1=name1,
            selection2=name2,
            params=params,
            label=f"bbm_{interface}",
            weight=10.0,
        )
        restraint.add_to_model()
        output_objects.append(restraint)

    densities = IMP.atom.Selection(
        hierarchy, representation_type=IMP.atom.DENSITIES
    ).get_selected_particles()
    em_restraint = IMP.bayesianem.restraint.GaussianEMRestraintWrapper(
        densities,
        str(DATA_DIR / "gmms" / "emd_11019_gmmfit_200.txt"),
        scale_target_to_mass=True,
        slope=0.2,
    )
    em_restraint.set_label("EM")
    em_restraint.add_to_model()
    em_restraint.set_weight(1.0)
    print("Initial EM score:", em_restraint.evaluate())
    output_objects.append(em_restraint)

    pre_shuffle = str(rex1_dir / "pre_shuffle.rmf3")
    output = IMP.pmi.output.Output()
    output.init_rmf(pre_shuffle, hierarchies=[hierarchy])
    output.write_rmf(pre_shuffle)
    output.close_rmf(pre_shuffle)

    # REX1 places DNA2 with the CIA proteins fixed.
    IMP.pmi.tools.shuffle_configuration(
        [molecules["dna2"]],
        bounding_box=((70, 70, -150), (270, 270, 50)),
        cutoff=2.0,
        niterations=200,
    )
    for name in ("ciao1", "cia2b", "mms19"):
        dof.disable_movers(molecules[name].get_residues())

    exchange_options = {
        "root_hier": hierarchy,
        "output_objects": output_objects,
        "monte_carlo_steps": 20,
        "number_of_best_scoring_models": 0,
        "mmcif": False,
        "score_moved": True,
        "write_initial_rmf": True,
        "monte_carlo_temperature": 1,
        "replica_exchange_minimum_temperature": 1.0,
        "replica_exchange_maximum_temperature": 4.0,
    }
    rex1 = IMP.pmi.macros.ReplicaExchange(
        model,
        monte_carlo_sample_objects=dof.get_movers(),
        global_output_directory=str(rex1_dir),
        number_of_frames=200,
        **exchange_options,
    )
    rex1.execute_macro()

    # REX2 moves all four rigid bodies and includes excluded volume.
    dof.enable_all_movers()
    ev_restraint = IMP.pmi.restraints.stereochemistry.ExcludedVolumeSphere(
        included_objects=hierarchy, label="EV", resolution=10
    )
    ev_restraint.add_to_model()
    output_objects.append(ev_restraint)

    rex2 = IMP.pmi.macros.ReplicaExchange(
        model,
        monte_carlo_sample_objects=dof.get_movers(),
        global_output_directory=str(run_dir / "REX2"),
        number_of_frames=5000,
        replica_exchange_object=rex1.get_replica_exchange_object(),
        **exchange_options,
    )
    start = perf_counter()
    rex2.execute_macro()
    print("Time taken for REX2:", perf_counter() - start)


if __name__ == "__main__":
    main()
