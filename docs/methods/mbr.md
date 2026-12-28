# Match between runs

With `general.mbr_step_enabled: true`, AlphaDIA searches the runs twice. The first search uses the whole library. Its identifications over all runs make a small library (the MBR library), and the second search, the MBR step, looks for them again in every run. A run can so gain precursors that the first search only identified in other runs. They are called _transfers_.

Most false identifications of the MBR step are transfers. A q-value over all precursors of a run does not show this, because the many true precursors hide them. AlphaDIA therefore filters the transfers on their own. The thresholds are `fdr.fdr` (default 1 %), except for the protein groups of a run:

1. **Transfers in a run.** The q-value of a transfer is calculated among the transfers of the run that the first search identified in the same number of runs. All other precursors keep the q-value of the run.
2. **First search.** An identification of the first search stays in its run, with its fragments, if the MBR step does not find it again.
3. **Transfers over all runs.** A transferred precursor also needs a q-value among the transferred precursors of all runs. The score is its best score over the runs.
4. **Protein groups.** A protein group needs a q-value of at most `fdr.mbr_run_protein_fdr` (default 5 %) among the groups of the run. This q-value is in the column `pg.run_qval` of the precursor table, so you can filter more strictly. If the group has only transfers in the run, it also needs 1 % among all such groups of all runs. The protein q-value over all runs (`pg.qval`) is the one of the first search and stays at 1 %.

5. **Protein groups need a confident precursor.** A protein group stays in a run if one of its precursors there passes a q-value over all runs, or if the group is in more than half of the runs. The q-value is the one of the first search, from the best score of each precursor over the runs. *Example:* a single peptide passes 1 % in run 3 and gives run 3 a protein group. No other run finds it, and over all runs it fails. The group is removed from run 3. Each run adds other false precursors while the true ones repeat, so such groups are often false.

The last filter is also used in the first search and in a search without MBR. It removes nothing if there is only one run.

A precursor or protein group that is rejected in a run has no quantity in this run, also in the matrices.

With multiplexing, the channels get new q-values after the search. Filter 1 then only selects the precursors for this step.

A multistep search switches the filters on by itself. If you start the two searches one by one, as in a [distributed search](dist_search_setup.md), set `fdr.mbr_first_step_folder` in the config of the second search to the absolute path of the folder that has the `quant` folder of the first search.
