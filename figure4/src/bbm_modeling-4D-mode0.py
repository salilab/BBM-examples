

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
import time
import sys

from example_paths import DATA_DIR, OUTPUT_DIR, PARAMETER_DIR

i_kappa = float(sys.argv[1])
i_sigma = float(sys.argv[2])

print(sys.argv)

mdl = IMP.Model()
s = IMP.pmi.topology.System(mdl)
st = s.create_state()

outpath = str(OUTPUT_DIR)

output_subdir = '-MODE0-Reference'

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

hier = s.build()
dof = IMP.pmi.dof.DegreesOfFreedom(mdl)
output_objects = []

#------RIGID BODIES---------#
for i, mol in enumerate(molecules):
	dof.create_rigid_body(rigid_parts = mol, 
		max_trans=0.1,
		max_rot=0.01,
		name='1GP2'+str(i)+'_rb')

bbm_param_file = str(PARAMETER_DIR / f"1gp2_gvmf_{i_kappa}_{i_sigma}_params.pkl")
    
    

#----------BBM RESTRAINT------------#
params = IMP.bbm.restraints.GaussianVMFMixtureParameters.from_file(bbm_param_file)

print("params:",params.weights, params.mu_q, params.kappa, params.mu_t, params.sigma,)

gvmfr = IMP.bbm.restraints.GaussianVMFMixturePairRestraint(
	root_hier=hier,
	selection1="1GP2A",
	selection2="1GP2B",
	params=params,label="bbm_1GP2",weight=10.0)
gvmfr.add_to_model()
output_objects.append(gvmfr)

print("#INTIAL SCORES:")
print(gvmfr.evaluate())

global_output_path = os.path.join(outpath,'./REX1_k'+str(i_kappa)+'_s'+str(i_sigma)+output_subdir+'/')

os.makedirs(global_output_path, exist_ok=True)

with open(global_output_path+'pre_shuffle_score.out','w') as outs:
	outs.write("GaussianVMFMixturePairScore_" + gvmfr.label + ":" + str(gvmfr.evaluate()))

# write a single-frame RMF to view the model
out = IMP.pmi.output.Output()
out.init_rmf(global_output_path+"/pre_shuffle.rmf3", hierarchies=[hier])
out.write_rmf(global_output_path+"/pre_shuffle.rmf3")
out.close_rmf(global_output_path+"/pre_shuffle.rmf3")


dof.disable_movers(molecules[1].get_residues())

# write a single-frame RMF to view the model
out = IMP.pmi.output.Output()

# Quick optimization
dof.optimize_flexible_beads(50)

rex1 = IMP.pmi.macros.ReplicaExchange(
	mdl,
	root_hier=hier,
	monte_carlo_sample_objects=dof.get_movers(),
	global_output_directory= global_output_path,
	output_objects=output_objects,
	monte_carlo_steps=100,
	number_of_best_scoring_models=0,
	mmcif=False,
	number_of_frames=20000,
	score_moved=True,
	write_initial_rmf=True,
	monte_carlo_temperature=1,
	replica_exchange_minimum_temperature=1.0,
	replica_exchange_maximum_temperature=4.0)

# time this step
t1 = time.time()
rex1.execute_macro()
dt2 = time.time() - t1
