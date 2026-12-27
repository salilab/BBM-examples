

import IMP
import IMP.atom
import IMP.bayesianem
import IMP.bayesianem.restraint
import IMP.pmi
import IMP.pmi.dof
import IMP.pmi.macros
import IMP.pmi.restraints
import IMP.pmi.restraints.stereochemistry
import IMP.pmi.topology
import IMP.bbm
import IMP.bbm.restraints

import os
import time
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "CIA-PRI"
OUTPUT_DIR = ROOT / "output" / "CIA-PRI"
REFERENCE_PDB = DATA_DIR / "bbm_param" / "reference" / "CIA_Reference_Complex_Pri12.pdb"

parser = argparse.ArgumentParser(description="Sample CIA-PRI with BBM and a cryo-EM density.")
parser.add_argument("model_num", type=int, help="Run number used in the output directory name")
parser.add_argument("--parameter-dir", type=Path, default=DATA_DIR / "bbm_param",
                    help="Directory containing the five fitted BBM pickles.")
args = parser.parse_args()
if not REFERENCE_PDB.is_file():
    parser.error(f"Missing {REFERENCE_PDB}. Extract the example data first.")

# Colors
Rcolor1 = plt.get_cmap('Set3', 12) #No of colors in Set3 = 12
Rcolor2 = plt.get_cmap('Pastel1', 8) #No of colors in Pastel1 = 8
Rcolor3 = plt.get_cmap('tab20', 20) #No of colors in tab20c = 20
Rcolor4 = plt.get_cmap('tab20c', 20) #No of colors in tab20c = 20
Rcolor5 = plt.get_cmap('tab20b', 20) #No of colors in tab20b = 20
Rcolors = iter(np.vstack((
	Rcolor1(np.linspace(0,1,12))[:,0:3],
	Rcolor2(np.linspace(0,1,8))[:,0:3],
	Rcolor3(np.linspace(0,1,20))[:,0:3],
	Rcolor4(np.linspace(0,1,20))[:,0:3],
	Rcolor5(np.linspace(0,1,20))[:,0:3]
	)))


EM_SLOPE=0.2; EMR_WEIGHT=1.0
mc_trans=2.0; mc_rot=0.1;

mdl = IMP.Model()
s = IMP.pmi.topology.System(mdl)
st = s.create_state()


outpath = str(OUTPUT_DIR / f"run_{args.model_num}")
os.makedirs(os.path.join(outpath, "REX1"), exist_ok=True)

CIAO1_mol_seqs = IMP.pmi.topology.Sequences(str(DATA_DIR / "fasta" / "CIAO1_O76071.fasta"))
CIA2B_mol_seqs = IMP.pmi.topology.Sequences(str(DATA_DIR / "fasta" / "CIA2B_Q9Y3D0.fasta"))
MMS19_mol_seqs = IMP.pmi.topology.Sequences(str(DATA_DIR / "fasta" / "MMS19_Q96T76.fasta"))
PRI1_mol_seqs = IMP.pmi.topology.Sequences(str(DATA_DIR / "fasta" / "PRI1_P49642.fasta"))
PRI2_mol_seqs = IMP.pmi.topology.Sequences(str(DATA_DIR / "fasta" / "PRI2_P49643.fasta"))

resolution_loop = 10
resolution_loop1 = 5

resolution_rgb = [1, 10]

PROT_rgb = {};PROT_loop = {};
PROT_rgb['pri2'] = [[16,256],[272,456]]
PROT_loop['pri2'] = [[257,271]]


rcolor = next(Rcolors);molname = 'ciao1';
CIAO1_mol1 = st.create_molecule('ciao1', sequence=CIAO1_mol_seqs['ciao1'], chain_id='A')
CIAO1_atomic1 = CIAO1_mol1.add_structure(str(REFERENCE_PDB), chain_id='A', offset=0, ca_only = True)
CIAO1_atomic1_res = CIAO1_mol1.get_atomic_residues()
CIAO1_mol1.add_representation(CIAO1_atomic1_res, 
	resolutions=resolution_rgb,
	color=rcolor,
	density_residues_per_component=10,
	density_prefix=outpath+'/'+molname+'_gmm',
	density_force_compute=True,
	density_voxel_size=5.0)

rcolor = next(Rcolors);molname = 'cia2b';
CIA2B_mol1 = st.create_molecule('cia2b', sequence=CIA2B_mol_seqs['cia2b'], chain_id='B')
CIA2B_atomic1 = CIA2B_mol1.add_structure(str(REFERENCE_PDB), chain_id='B', offset=0, ca_only = True)
CIA2B_atomic1_res = CIA2B_mol1.get_atomic_residues()
CIA2B_mol1.add_representation(CIA2B_atomic1_res, 
	resolutions=resolution_rgb,
	color=rcolor,
	density_residues_per_component=10,
	density_prefix=outpath+'/'+molname+'_gmm',
	density_force_compute=True,
	density_voxel_size=5.0)

rcolor = next(Rcolors);molname = 'mms19';
MMS19_mol1 = st.create_molecule('mms19', sequence=MMS19_mol_seqs['mms19'], chain_id='C')
MMS19_atomic1 = MMS19_mol1.add_structure(str(REFERENCE_PDB), chain_id='C', offset=0, ca_only = True)
MMS19_atomic1_res = MMS19_mol1.get_atomic_residues()
MMS19_mol1.add_representation(MMS19_atomic1_res, 
	resolutions=resolution_rgb, #resolutions=[1, 10], 
	color=rcolor,
	density_residues_per_component=10,
	density_prefix=outpath+'/'+molname+'_gmm',
	density_force_compute=True,
	density_voxel_size=5.0)

rcolor = next(Rcolors);molname = 'pri1';
PRI1_mol1 = st.create_molecule('pri1', sequence=PRI1_mol_seqs['pri1'], chain_id='S')
PRI1_atomic1 = PRI1_mol1.add_structure(str(REFERENCE_PDB), chain_id='S', offset=0, ca_only = True)
PRI1_atomic1_res = PRI1_mol1.get_atomic_residues()
PRI1_mol1.add_representation(PRI1_atomic1_res, 
	resolutions=resolution_rgb, #resolutions=[1, 10], 
	color=rcolor,
	density_residues_per_component=10,
	density_prefix=outpath+'/'+molname+'_gmm',
	density_force_compute=True,
	density_voxel_size=5.0)


rcolor = next(Rcolors);molname = 'pri2';
PRI2_mol1 = st.create_molecule('pri2', sequence=PRI2_mol_seqs['pri2'], chain_id='L')
PRI2_atomic1 = PRI2_mol1.add_structure(str(REFERENCE_PDB), chain_id='L', offset=0, ca_only = True)
PRI2_atomic1_res = PRI2_mol1.get_atomic_residues()
s
PRI2_mol1.add_representation(PRI2_mol1[PROT_rgb['pri2'][0][0]-1:PROT_rgb['pri2'][0][1]], 
	resolutions=resolution_rgb,color=rcolor,density_residues_per_component=10,density_prefix=outpath+'/'+molname+'_0_gmm',
	density_force_compute=True,density_voxel_size=5.0)
PRI2_mol1.add_representation(PRI2_mol1[PROT_rgb['pri2'][1][0]-1:PROT_rgb['pri2'][1][1]], 
	resolutions=resolution_rgb,color=rcolor,density_residues_per_component=10,density_prefix=outpath+'/'+molname+'_1_gmm',
	density_force_compute=True,density_voxel_size=5.0)

PRI2_mol1.add_representation(PRI2_mol1[PROT_loop['pri2'][0][0]-1:PROT_loop['pri2'][0][1]], 
	resolutions=resolution_loop1,color=rcolor,density_force_compute=True, setup_particles_as_densities=True)



molecules = []
molecules.append(CIAO1_mol1)
molecules.append(CIA2B_mol1)
molecules.append(MMS19_mol1)
molecules.append(PRI1_mol1)
molecules.append(PRI2_mol1)

hier = s.build()
dof = IMP.pmi.dof.DegreesOfFreedom(mdl)
output_objects = []

# #------RIGID BODIES---------#

for i, mol in enumerate(molecules):
	protnamecopy = IMP.pmi.get_molecule_name_and_copy(mol.get_hierarchy())
	protname, protcopy = protnamecopy.split('.')

	if protname in PROT_rgb.keys():

		for j, rbs in enumerate(PROT_rgb[protname]):

			rbresidues = []

			rgb_res_sel1 = IMP.atom.Selection(hier,
				molecule=protname,
				resolution=IMP.atom.ALL_RESOLUTIONS,
				copy_index = int(protcopy),
				residue_indexes=range(rbs[0],rbs[1]+1)).get_selected_particles()

			rgb_res_sel1_dens = IMP.atom.Selection(hier,
				molecule=protname,
				resolution=IMP.atom.ALL_RESOLUTIONS,
				copy_index = int(protcopy),
				representation_type=IMP.atom.DENSITIES,
				residue_indexes=range(rbs[0],rbs[1]+1)).get_selected_particles()

			rbresidues+=rgb_res_sel1[:]
			rbresidues+=rgb_res_sel1_dens[:]

			if len(rbresidues)!=0:
				dof.create_rigid_body(
					rigid_parts=rbresidues,
					max_trans=mc_trans, max_rot=mc_rot, 
					nonrigid_max_trans=mc_trans, name=protnamecopy+'_rb'+str(j))

		if protname in PROT_loop.keys():

			for j,loop in enumerate(PROT_loop[protname]):

				fbresidues = []

				loop_res_sel1 = IMP.atom.Selection(hier,
					molecule=protname,
					resolution=IMP.atom.ALL_RESOLUTIONS,
					copy_index = int(protcopy),
					residue_indexes=range(loop[0],loop[1]+1)).get_selected_particles()

				loop_res_sel1_dens = IMP.atom.Selection(hier,
					molecule=protname,
					resolution=IMP.atom.ALL_RESOLUTIONS,
					copy_index = int(protcopy),
					representation_type=IMP.atom.DENSITIES,
					residue_indexes=range(loop[0],loop[1]+1)).get_selected_particles()

				fbresidues+=loop_res_sel1[:]
				fbresidues+=loop_res_sel1_dens[:]

				dof.create_flexible_beads(
					flex_parts=fbresidues,
					max_trans=mc_trans)

	else:
		dof.create_rigid_body(rigid_parts = mol, 
			max_trans=mc_trans,
			max_rot=mc_rot,
			name=protnamecopy+'_rb')


#------Connectivity Restraint---------#
for i, mol in enumerate(molecules):
	cr = IMP.pmi.restraints.stereochemistry.ConnectivityRestraint(mol)
	cr.add_to_model()
	output_objects.append(cr)



# The order of the selections matches the fitted reference frames.
interfaces = (
    ("ciao1_cia2b", "ciao1", "cia2b"),
    ("cia2b_mms19", "cia2b", "mms19"),
    ("pri1_ciao1", "pri1", "ciao1"),
    ("pri2_mms19", (272, 456, "pri2"), "mms19"),
    ("pri1_pri2", "pri1", (16, 256, "pri2")),
)
for interface, selection1, selection2 in interfaces:
    params = IMP.bbm.restraints.GaussianVMFMixtureParameters.from_file(
        str(args.parameter_dir / f"{interface}_params.pkl")
    )
    restraint = IMP.bbm.restraints.GaussianVMFMixturePairRestraint(
        root_hier=hier, selection1=selection1, selection2=selection2,
        params=params, label=f"bbm_{interface}", weight=10.0,
    )
    restraint.add_to_model()
    output_objects.append(restraint)

densities = IMP.atom.Selection(hier, representation_type=IMP.atom.DENSITIES).get_selected_particles()
gmmfilename =  str(DATA_DIR / "gmms" / "emd_11016_gmmfit_200.txt")

gem = IMP.bayesianem.restraint.GaussianEMRestraintWrapper(
	densities, gmmfilename,
	scale_target_to_mass=True, slope=EM_SLOPE)

gem.set_label("EM")
gem.add_to_model()
gem.set_weight(EMR_WEIGHT)
t0 = gem.evaluate()
print('Eval. EM at t0: ', t0)
output_objects.append(gem)


global_output_path = os.path.join(outpath,'./REX1/')


# write a single-frame RMF to view the model
out = IMP.pmi.output.Output()
out.init_rmf(global_output_path+"/pre_shuffle.rmf3", hierarchies=[hier])
out.write_rmf(global_output_path+"/pre_shuffle.rmf3")
out.close_rmf(global_output_path+"/pre_shuffle.rmf3")


AIP1 = [170, 170, -50] #AIP = Approximate Initial Position
AIP2 = [170, 290, 260]

DELTA = 100
BBBOX1 = [
[AIP1[0]-DELTA,AIP1[1]-DELTA,AIP1[2]-DELTA],
[AIP1[0]+DELTA,AIP1[1]+DELTA,AIP1[2]+DELTA]
]
BBBOX2 = [
[AIP2[0]-DELTA,AIP2[1]-DELTA,AIP2[2]-DELTA],
[AIP2[0]+DELTA,AIP2[1]+DELTA,AIP2[2]+DELTA]
]

IMP.pmi.tools.shuffle_configuration([molecules[3]], 
	bounding_box=BBBOX1, 
	max_translation=100, 
	cutoff = 2.0,
	niterations = 200,
 	verbose=False)

IMP.pmi.tools.shuffle_configuration([molecules[4]], 
	bounding_box=BBBOX2, 
	max_translation=100, 
	cutoff = 2.0,
	niterations = 200,
 	verbose=False)



dof.disable_movers(molecules[0].get_residues()) #FIX CIAO1 for REX1
dof.disable_movers(molecules[1].get_residues()) #FIX CIA2B for REX1
dof.disable_movers(molecules[2].get_residues()) #FIX MMS19 for REX1


# write a single-frame RMF to view the model
out = IMP.pmi.output.Output()

# Quick optimization
dof.optimize_flexible_beads(50)

rex1 = IMP.pmi.macros.ReplicaExchange(
	mdl,
	root_hier=hier,
	monte_carlo_sample_objects=dof.get_movers(),
	global_output_directory= os.path.join(outpath,'./REX1/'),
	output_objects=output_objects,
	monte_carlo_steps=20,
	number_of_best_scoring_models=0,
	mmcif=False,
	number_of_frames=200,
	score_moved=True,
	write_initial_rmf=True,
	monte_carlo_temperature=1,
	replica_exchange_minimum_temperature=1.0,
	replica_exchange_maximum_temperature=4.0)

# time this step
t1 = time.time()
rex1.execute_macro()
dt2 = time.time() - t1


dof.enable_all_movers()

#------Excluded Vlume Restraint---------#
evr = IMP.pmi.restraints.stereochemistry.ExcludedVolumeSphere(
	included_objects=hier,
	label = 'EV',
	resolution=10)
evr.add_to_model()
output_objects.append(evr)


rex1_obj = rex1.get_replica_exchange_object()
rex2 = IMP.pmi.macros.ReplicaExchange(
	mdl,
	root_hier=hier,
	monte_carlo_sample_objects=dof.get_movers(),
	global_output_directory= os.path.join(outpath,'./REX2/'),
	output_objects=output_objects,
	monte_carlo_steps=20,
	number_of_best_scoring_models=0,
	mmcif=False,
	number_of_frames=5000,
	score_moved=True,
	write_initial_rmf=True,
	em_object_for_rmf=None,
	monte_carlo_temperature=1,
	replica_exchange_minimum_temperature=1.0,
	replica_exchange_maximum_temperature=4.0,
	replica_exchange_object = rex1_obj)



# time this step
t1 = time.time()
rex2.execute_macro()
dt2 = time.time() - t1
print("Time taken for REX2:",dt2)
