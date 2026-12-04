"""Example: difference two Roman WFI Level 2 (`_cal.asdf`) files with sfft.spaceflow.SpaceL2_Flow.

    python read_roman_l2.py science_cal.asdf reference_cal.asdf --output-dir difference --cache-dir ~/.cache/sfft_romanl2

The ASDF reader itself lives in the optional package utility sfft.spaceflow.utils.roman_l2 (`pip install 'sfft-romansnpit[roman]'`):

    from sfft.spaceflow import SpaceL2_Flow
    from sfft.spaceflow.utils import flow_inputs

    inputs, keywords = flow_inputs("science_cal.asdf", "reference_cal.asdf")
    flow = SpaceL2_Flow(*inputs, output_dir="difference", **keywords)
    record = flow.run()
"""
import argparse

from sfft.spaceflow.utils.roman_l2 import KEEP_FLAGS, bad_pixel_bits, flow_inputs, read_cal_asdf

__all__ = ["KEEP_FLAGS", "bad_pixel_bits", "flow_inputs", "read_cal_asdf", "main"]


def main():
    parser = argparse.ArgumentParser(description="Difference two Roman WFI Level 2 files with sfft.spaceflow.SpaceL2_Flow.")
    parser.add_argument("science", help="the science exposure's _cal.asdf (its grid is the products' grid)")
    parser.add_argument("reference", help="the reference exposure's _cal.asdf, same filter")
    parser.add_argument("--output-dir", default="spaceflow_output", help="where the products are written (default %(default)s)")
    parser.add_argument("--cache-dir", default=None, help="folder for the STPSF PSF models (default ~/.cache/sfft_romanl2)")
    parser.add_argument("--backend", default="auto", choices=["auto", "gpu", "cpu"], help="default %(default)s")
    parser.add_argument("--crop-px", type=int, default=None, help="work on a crop_px x crop_px part of the science exposure, for a quick look")
    args = parser.parse_args()

    from sfft.spaceflow import SpaceL2_Flow
    inputs, keywords = flow_inputs(args.science, args.reference)
    flow = SpaceL2_Flow(*inputs, output_dir=args.output_dir, backend=args.backend, crop_px=args.crop_px, cache_dir=args.cache_dir, **keywords)
    record = flow.run()
    print(f"done in {record['timings']['total']:.0f} s on the {record['backend']['used'].upper()}; products in {args.output_dir}")


if __name__ == "__main__":      # the guard is needed: the STPSF PSF source evaluates PSFs in spawned worker processes
    main()
