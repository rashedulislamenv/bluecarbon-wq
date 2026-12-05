"""bluecarbon: screening tools for coastal blue carbon and water quality.

Modules
-------
``stock``
    Soil organic carbon stocks from sediment core intervals.
``sequester``
    Projection of soil carbon accumulation with Monte Carlo uncertainty.
``predict``
    Data-driven predictor of soil carbon density from site covariates.
``wqi``
    CCME Water Quality Index.
``cli``
    Command-line interface (``python -m bluecarbon.cli <tool> ...``).
"""

from . import predict, sequester, stock, wqi

__version__ = "0.1.0"
__all__ = ["predict", "sequester", "stock", "wqi", "__version__"]
