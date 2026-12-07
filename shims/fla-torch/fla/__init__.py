"""Pure-PyTorch stand-in for flash-linear-attention 0.5.2: only fla.layers.kda.KimiDeltaAttention.

Haas checks the installed distribution's version (``flash-linear-attention==0.5.2``), so
this package is installed under that name and version on platforms without Triton.
"""

__version__ = "0.5.2"
