from alphadia.raw_data.alpharaw_wrapper import (
    AlphaRawBase,
    MzML,
    Sciex,
    Thermo,
)
from alphadia.raw_data.bruker import TimsTOFTranspose
from alphadia.raw_data.ztscan import SciexZTScan

# TODO: inverse the dependency here:
from alphadia.search.python.jitclasses.alpharaw_jit import AlphaRawJIT
from alphadia.search.python.jitclasses.bruker_jit import TimsTOFTransposeJIT

DiaData = TimsTOFTranspose | AlphaRawBase | MzML | Sciex | SciexZTScan | Thermo
DiaDataJIT = TimsTOFTransposeJIT | AlphaRawJIT
