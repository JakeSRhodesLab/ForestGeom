import numpy as np
import pytest
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.utils import check_random_state

from forestgeom.adapters.sklearn_forest import SklearnForestAdapter


@pytest.mark.parametrize("forest_class", [RandomForestRegressor, ExtraTreesRegressor])
@pytest.mark.parametrize("max_samples", [None, 0.5, 7])
def test_bootstrap_metadata_respects_max_samples(forest_class, max_samples):
    X = np.arange(60).reshape(20, 3)
    forest = forest_class(
        n_estimators=3, bootstrap=True, max_samples=max_samples, random_state=0
    ).fit(X, X[:, 0])
    # Independent draw reconstruction also supports sklearn versions before
    # forests exposed estimators_samples_. No sample weights are used here.
    n_draws = 20 if max_samples is None else (10 if max_samples == 0.5 else 7)
    expected_counts = np.column_stack([
        np.bincount(
            check_random_state(tree.random_state).randint(0, len(X), n_draws),
            minlength=len(X),
        )
        for tree in forest.estimators_
    ])
    adapter = SklearnForestAdapter(forest)

    np.testing.assert_array_equal(adapter.get_in_bag_counts(X), expected_counts)
    np.testing.assert_array_equal(adapter.get_oob_mask(X), expected_counts == 0)
