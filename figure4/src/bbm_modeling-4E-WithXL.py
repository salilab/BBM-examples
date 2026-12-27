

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

import matplotlib.colors as mcolors

import os
from contextlib import chdir
import time
import sys

from example_paths import DATA_DIR, OUTPUT_DIR, PARAMETER_DIR

i_kappa = float(sys.argv[1])
i_sigma = float(sys.argv[2])
run_id = int(sys.argv[3])

print(sys.argv)

mdl = IMP.Model()
s = IMP.pmi.topology.System(mdl)
st = s.create_state()

outsubdir = 'WITHXL-k100s1'

Rcolors = iter([mcolors.to_rgb("lightcoral"),mcolors.to_rgb("mediumslateblue")])

rcolor = next(Rcolors)
mol_seqs = IMP.pmi.topology.Sequences(str(DATA_DIR / "1gp2.fasta"))
NupX_mol1 = st.create_molecule('1GP2A', sequence=mol_seqs['1gp2_alpha'], chain_id='A')
NupX_atomic1 = NupX_mol1.add_structure(str(DATA_DIR / "1gp2-alpha-beta_superimposed" / "model_0_sup.pdb"), chain_id='A', offset=0, ca_only = True)
NupX_atomic1_res = NupX_mol1.get_atomic_residues()
NupX_mol1.add_representation(NupX_atomic1_res, resolutions=[1, 10],color=rcolor)

rcolor = next(Rcolors)
NupX_mol2 = st.create_molecule('1GP2B', sequence=mol_seqs['1gp2_beta'], chain_id='B')
NupX_atomic2 = NupX_mol2.add_structure(str(DATA_DIR / "1gp2-alpha-beta_superimposed" / "model_0_sup.pdb"), chain_id='B', offset=0, ca_only = True)
NupX_atomic2_res = NupX_mol2.get_atomic_residues()
NupX_mol2.add_representation(NupX_atomic2_res, resolutions=[1, 10], color=rcolor)

molecules = []
molecules.append(NupX_mol1)
molecules.append(NupX_mol2)

all_mols = {}
all_mols['1GP2A']=[NupX_mol1]
all_mols['1GP2B']=[NupX_mol2]

hier = s.build()
dof = IMP.pmi.dof.DegreesOfFreedom(mdl)
output_objects = []

#------RIGID BODIES---------#
for i, mol in enumerate(molecules):
	dof.create_rigid_body(rigid_parts = mol, 
		max_trans=1.0,
		max_rot=0.1,
		name='1GP2'+str(i)+'_rb')



bbm_param_file = str(PARAMETER_DIR / f"1gp2_gvmf_{i_kappa}_{i_sigma}_params.pkl")
    
    

#----------BBM RESTRAINT------------#
params = IMP.bbm.restraints.GaussianVMFMixtureParameters.from_file(bbm_param_file)
print("params:",params.weights, params.mu_q, params.kappa, params.mu_t, params.sigma,)

gvmfr = IMP.bbm.restraints.GaussianVMFMixturePairRestraint(
	root_hier=hier,
	selection1="1GP2A",
	selection2="1GP2B",
	params=params,label="bbm_1GP2",weight=1.0)
gvmfr.add_to_model()
output_objects.append(gvmfr)

print("#INTIAL SCORES:")
print(gvmfr.evaluate())


#-----------CROSSLINK RESTRAINT---------#
from crosslink_restraint import CrosslinkRestraint
crosslink_file = str(DATA_DIR / "crosslinks" / "synthetic_xls.csv")

xl_cut = 30; xl_slope = 0.001; xl_weight = 2000.0; xl_resolution = 1.0; xl_linker = "DSS"; xl_label= "XL_1GP2"
global_output_path = str(OUTPUT_DIR / outsubdir / f"REX1_Run{run_id}_k{i_kappa}_s{i_sigma}")

os.makedirs(global_output_path, exist_ok=True)

with chdir(global_output_path):
	xlr = CrosslinkRestraint(hier,all_mols,crosslink_file,xl_cut,xl_slope,xl_resolution,xl_label,xl_linker,xl_weight,xl_type='ALL')
xlr.add_to_model()
output_objects.append(xlr)


#------Excluded Volume Restraint---------#
evr = IMP.pmi.restraints.stereochemistry.ExcludedVolumeSphere(
	included_objects=hier,
	kappa = 10,
	label = 'EV',
	resolution=1)
evr.add_to_model()
output_objects.append(evr)


with open(os.path.join(global_output_path, "pre_shuffle_score.out"),'w') as outs:
	outs.write("GaussianVMFMixturePairScore_" + gvmfr.label + ":" + str(gvmfr.evaluate()))

# write a single-frame RMF to view the model
out = IMP.pmi.output.Output()
out.init_rmf(global_output_path+"/pre_shuffle.rmf3", hierarchies=[hier])
out.write_rmf(global_output_path+"/pre_shuffle.rmf3")
out.close_rmf(global_output_path+"/pre_shuffle.rmf3")

IMP.pmi.tools.shuffle_configuration(molecules[0], 
	bounding_box=((-1000,-1000,-1000),(1000,1000,1000)), 
	max_translation=500, 
	cutoff = 2.0,
	niterations = 200,
	verbose=False)
dof.disable_movers(molecules[1].get_residues())


# write a single-frame RMF to view the model
out = IMP.pmi.output.Output()


# Quick optimization
dof.optimize_flexible_beads(50)

rex1 = IMP.pmi.macros.ReplicaExchange(
	mdl,
	root_hier=hier,
	monte_carlo_sample_objects=dof.get_movers(),
	global_output_directory=global_output_path,
	output_objects=output_objects,
	monte_carlo_steps=50,
	number_of_best_scoring_models=0,
	mmcif=False,
	number_of_frames=2000,
	score_moved=True,
	write_initial_rmf=True,
	monte_carlo_temperature=2,
	replica_exchange_minimum_temperature=1.0,
	replica_exchange_maximum_temperature=4.0)

# time this step
t1 = time.time()
rex1.execute_macro()
dt2 = time.time() - t1

