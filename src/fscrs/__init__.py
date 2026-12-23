"""FSCRS: Fossa-optimised Spatial Clustering Retrieval System.

Attribute selection (Fossa, GA or binary PSO) and a DBSCAN cluster index for
query-by-example retrieval over document collections stored in MongoDB.
"""
__version__ = "1.0.0"

from fscrs.api import FSCRS                      # noqa: E402
from fscrs.features import Block, Schema         # noqa: E402
from fscrs.relevance import Relevance, SameValueRelevance   # noqa: E402
from fscrs import presets                        # noqa: E402

__all__ = ["FSCRS", "Block", "Schema", "Relevance", "SameValueRelevance", "presets", "__version__"]
