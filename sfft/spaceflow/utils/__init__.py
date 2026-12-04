"""Optional utilities for sfft.spaceflow.

  roman_l2  read Roman WFI Level 2 `_cal.asdf` files with roman_datamodels into the array and keyword inputs of SpaceL2_Flow / SpaceL2_Prep
            (install optional dependency: pip install 'sfft-romansnpit[roman]')
"""
from .roman_l2 import KEEP_FLAGS, bad_pixel_bits, flow_inputs, read_cal_asdf

__all__ = ["KEEP_FLAGS", "bad_pixel_bits", "flow_inputs", "read_cal_asdf"]
