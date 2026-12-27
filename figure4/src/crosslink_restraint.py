
from collections import OrderedDict
import IMP.pmi
import ihm.cross_linkers
import IMP.pmi.restraints.crosslinking
import ihm.cross_linkers
from IMP.pmi.io.crosslink import FilterOperator as FO
import operator

def get_inter_xl_restraints_only(cldb, valid_prot_pairs, valid_special_pair):

	for idx, values in cldb.data_base.items():
		new_data_basevalues = []
		for i, xl in enumerate(values):
			
			if xl['Protein1']==xl['Protein2']:
				continue

			if (tuple([xl['Protein1'],xl['Protein2']]) in valid_prot_pairs) or (tuple([xl['Protein2'],xl['Protein1']]) in valid_prot_pairs):
				new_data_basevalues.append(xl)

			if (tuple([xl['Protein1'],xl['Protein2']]) in valid_special_pair) or (tuple([xl['Protein2'],xl['Protein1']]) in valid_special_pair):
				new_data_basevalues.append(xl)

		cldb.data_base[idx]=new_data_basevalues

	cldb._update()

	return cldb

def add_proteins_copies_pmi2_prelims(cldb, all_mols):

	mol_copies=OrderedDict()
	
	for protkey, allmolssu in all_mols.items():
		numcopies = len(allmolssu)
		if protkey not in mol_copies.keys():
			mol_copies[protkey]=0
		mol_copies[protkey]+=numcopies

	for molname, numcopies in mol_copies.items():
		for nc in range(0,numcopies):
			if nc==0:
				#Add .0 to all molecules with 
				fo1 = IMP.pmi.io.crosslink.FilterOperator(cldb.protein1_key, operator.eq, molname)
				cldb.set_value(cldb.protein1_key,molname + '.0', fo1)

				fo2 = IMP.pmi.io.crosslink.FilterOperator(cldb.protein2_key, operator.eq, molname)
				cldb.set_value(cldb.protein2_key,molname + '.0', fo2)
			else:
				cldb.clone_protein('%s.0' % molname,'%s.%i' % (molname, nc))

	print("COPIES ADDED in XLDB:",mol_copies)
	
	return cldb

def CrosslinkRestraint(hier, all_mols, crosslink_file, xl_cut, xl_slope, xl_resolution, xl_label, xl_linker, xl_weight, xl_type='ALL'):

	ihm_xlnk_dict = {'DSS':ihm.cross_linkers.dss,'BS3':ihm.cross_linkers.bs3,'EDC':ihm.cross_linkers.edc}

	cldbkc1 = IMP.pmi.io.crosslink.CrossLinkDataBaseKeywordsConverter()

	cldbkc1.set_protein1_key("Protein1")
	cldbkc1.set_protein2_key("Protein2")
	cldbkc1.set_residue1_key("Residue1")
	cldbkc1.set_residue2_key("Residue2")

	cldb = IMP.pmi.io.crosslink.CrossLinkDataBase(cldbkc1)

	cldb.create_set_from_file(crosslink_file)

	xlr = IMP.pmi.restraints.crosslinking.CrossLinkingMassSpectrometryRestraint(
		root_hier=hier, 
		database=cldb, 
		length=xl_cut, 
		slope=xl_slope,
		resolution=xl_resolution, 
		label=xl_label,
		filelabel=xl_label,
		linker=ihm_xlnk_dict[xl_linker],
		weight=xl_weight)

	return xlr