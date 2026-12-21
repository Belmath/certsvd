"""certsvd: certified incremental truncated SVD (research code)."""
from .core import block_update, factored_norm, orth_complement, recompress
from .certify import CertifiedSVD, StepInfo
from .streams import LJBlockStream, burgers_snapshots, coulomb, entry_update_stream, lj, lj_block

__version__ = "1.0.1"
from .validated import ValidatedSVD, factor_norm_bounds, validated_block_update
