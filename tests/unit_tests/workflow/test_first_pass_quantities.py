import pandas as pd

from alphadia.constants.keys import SearchStepFiles
from alphadia.workflow.first_pass_quantities import (
    take_first_pass_quantities,
    take_first_pass_quantities_from,
)


def _psm_df(
    precursor_idx: list[int], sequences: list[str], decoy: list[int]
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "precursor_idx": precursor_idx,
            "sequence": sequences,
            "mods": "",
            "mod_sites": "",
            "charge": 2,
            "decoy": decoy,
        }
    )


def _frag_df(precursor_idx: list[int], intensity: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "precursor_idx": precursor_idx,
            "number": range(len(precursor_idx)),
            "intensity": intensity,
        }
    )


def test_precursor_identified_in_both_steps_keeps_the_library_step_quantities():
    # Given: PEPTIDE is identified in both steps with other precursor indices, and NEWONE only in the MBR step
    mbr_psm_df = _psm_df([10, 11], ["PEPTIDE", "NEWONE"], [0, 0])
    mbr_frag_df = _frag_df([10, 10, 11], [1.0, 2.0, 3.0])
    first_pass_psm_df = _psm_df([5], ["PEPTIDE"], [0])
    first_pass_frag_df = _frag_df([5, 5, 5], [7.0, 8.0, 9.0])

    # When: the fragment quantities are combined
    frag_df = take_first_pass_quantities(
        mbr_psm_df, mbr_frag_df, first_pass_psm_df, first_pass_frag_df
    )

    # Then: PEPTIDE has the library step fragments under its MBR index, and NEWONE keeps its MBR fragments
    peptide_intensities = sorted(
        frag_df.loc[frag_df["precursor_idx"] == 10, "intensity"]
    )
    newone_intensities = sorted(
        frag_df.loc[frag_df["precursor_idx"] == 11, "intensity"]
    )
    assert peptide_intensities == [7.0, 8.0, 9.0]
    assert newone_intensities == [3.0]
    assert list(frag_df.columns) == list(mbr_frag_df.columns)


def test_decoys_keep_their_mbr_step_quantities():
    # Given: a decoy with the same sequence in both steps
    mbr_psm_df = _psm_df([10], ["PEPTIDE"], [1])
    mbr_frag_df = _frag_df([10], [1.0])
    first_pass_psm_df = _psm_df([5], ["PEPTIDE"], [1])
    first_pass_frag_df = _frag_df([5], [7.0])

    # When: the fragment quantities are combined
    frag_df = take_first_pass_quantities(
        mbr_psm_df, mbr_frag_df, first_pass_psm_df, first_pass_frag_df
    )

    # Then: the decoy keeps its MBR step fragments
    assert frag_df["intensity"].tolist() == [1.0]


def test_raw_file_without_library_step_results_keeps_its_quantities(tmp_path):
    # Given: a quant directory without a folder for the raw file
    mbr_psm_df = _psm_df([10], ["PEPTIDE"], [0])
    mbr_frag_df = _frag_df([10], [1.0])

    # When: the fragment quantities are combined with that directory
    frag_df = take_first_pass_quantities_from(
        str(tmp_path), "missing_raw", mbr_psm_df, mbr_frag_df
    )

    # Then: the fragments do not change
    assert frag_df is mbr_frag_df


def test_library_step_results_are_read_from_the_raw_file_folder(tmp_path):
    # Given: library step results of the raw file in its folder of the quant directory
    raw_folder = tmp_path / "raw_1"
    raw_folder.mkdir()
    _psm_df([5], ["PEPTIDE"], [0]).to_parquet(
        raw_folder / SearchStepFiles.PSM_FILE_NAME
    )
    _frag_df([5], [7.0]).to_parquet(raw_folder / SearchStepFiles.FRAG_FILE_NAME)
    mbr_psm_df = _psm_df([10], ["PEPTIDE"], [0])
    mbr_frag_df = _frag_df([10], [1.0])

    # When: the fragment quantities are combined with that directory
    frag_df = take_first_pass_quantities_from(
        str(tmp_path), "raw_1", mbr_psm_df, mbr_frag_df
    )

    # Then: the precursor has the library step quantity
    assert frag_df["intensity"].tolist() == [7.0]
