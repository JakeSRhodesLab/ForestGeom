from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomTreesEmbedding,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)

from .sklearn_forest import SklearnForestAdapter
from .sklearn_gradient_boosting import SklearnGradientBoostingAdapter
from .base import EnsembleAdapter


try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    from .lgbm import LightGBMAdapter

    _LGBM_CLASSES = (LGBMClassifier, LGBMRegressor)
except ImportError:
    LightGBMAdapter = None
    _LGBM_CLASSES = ()


try:
    from xgboost import XGBClassifier, XGBRegressor
    from .xgb import XGBoostAdapter

    _XGB_CLASSES = (XGBClassifier, XGBRegressor)
except ImportError:
    XGBoostAdapter = None
    _XGB_CLASSES = ()


try:
    from proximity_forests import (
        ProximityForestClassifier,
        ProximityForestRegressor,
        ProximityIsolationForest,
    )
    from .proximity_forests import ProximityForestsAdapter
    _PROXIMITY_FOREST_CLASSES = (
        ProximityForestClassifier,
        ProximityForestRegressor,
        ProximityIsolationForest,
    )
except ImportError:
    ProximityForestsAdapter = None
    _PROXIMITY_FOREST_CLASSES = ()

_RF_ET_RTE_CLASSES = (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomTreesEmbedding,
)

_GBT_CLASSES = (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)


def make_adapter(estimator, weight_scheme=None):
    """
    Return an adapter for a built-in estimator or a custom forest.

    Custom forests expose the same get_* methods as EnsembleAdapter. Supported
    schemes are inferred from the methods implemented by the adapter or forest.

    If weight_scheme is provided, validate that the selected adapter supports
    this forest / weight_scheme combination.
    """
    if isinstance(estimator, EnsembleAdapter):
        adapter = estimator

    elif isinstance(estimator, _RF_ET_RTE_CLASSES):
        adapter = SklearnForestAdapter(estimator)

    elif isinstance(estimator, _GBT_CLASSES):
        adapter = SklearnGradientBoostingAdapter(estimator)
    elif _PROXIMITY_FOREST_CLASSES and isinstance(estimator, _PROXIMITY_FOREST_CLASSES):
        adapter = ProximityForestsAdapter(estimator)

    elif _LGBM_CLASSES and isinstance(estimator, _LGBM_CLASSES):
        adapter = LightGBMAdapter(estimator)

    elif _XGB_CLASSES and isinstance(estimator, _XGB_CLASSES):
        adapter = XGBoostAdapter(estimator)

    elif callable(getattr(estimator, "get_leaf_matrix", None)):
        adapter = EnsembleAdapter(estimator)

    else:
        supported = [
            "RandomForestClassifier/Regressor",
            "ExtraTreesClassifier/Regressor",
            "RandomTreesEmbedding",
            "GradientBoostingClassifier/Regressor",
        ]

        if _LGBM_CLASSES:
            supported.append("LGBMClassifier/Regressor")

        if _XGB_CLASSES:
            supported.append("XGBClassifier/Regressor")
        if _PROXIMITY_FOREST_CLASSES:
            supported.append(
                "ProximityForestClassifier/Regressor/IsolationForest"
            )

        raise TypeError(
            "Unsupported forest estimator. Expected one of: "
            + ", ".join(supported)
            + ", or a custom forest exposing get_leaf_matrix(X)."
        )

    if weight_scheme is not None:
        adapter.validate_weight_scheme(weight_scheme)

    return adapter
