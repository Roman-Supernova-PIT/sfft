"""SpaceSFFT_Flow: the name of the subtraction class in the SFFT 1.6.4 release, kept for its users.

    from sfft.SpaceSFFTFlow import SpaceSFFT_Flow

SpaceSFFT_Flow is sfft.SpaceSFFT, which runs either engine: engine='legacy' (the default: the release's own subtraction,
sfft.legacy.SpaceSFFTFlow.SpaceSFFT_Flow) or engine='romanL2' (sfft.spaceflow.subtract.SpaceL2_Sub).
"""
from .SpaceSFFT import SpaceSFFT

SpaceSFFT_Flow = SpaceSFFT
