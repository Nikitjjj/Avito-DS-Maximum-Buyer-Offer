import numpy as np
import pytest

from experiments.choice import features, gated, presence_data, read
from src.data import Chat, NONE


def test_gated_conserves_probability_with_noncontiguous_groups():
    owners = np.array([5, 1, 5, 4])
    prior = np.array([0., .2, 0., 0., .6, .9])
    result = gated(np.array([.1, .05, .3, 0.]), owners, prior)
    np.testing.assert_allclose(result, [.225, .2, .675, 0.])


@pytest.mark.parametrize('width,first', [(50, 46), (53, 49), (58, 46), (61, 49)])
def test_presence_uses_each_encoder_and_repeated_generation(width, first):
    X = np.zeros((2, width))
    X[:, 45] = .5
    if first == 49:
        X[:, 48] = .25
    X[:, first + 1] = .75
    X[1, first] = .64
    chats = [Chat('val:0', '1', 'Goods', (), '200'), Chat('val:1', '2', 'Services', (), NONE)]
    values, target = presence_data((chats, X, None, np.array([0, 0]), ['20', '200']))
    assert np.isfinite(values).all()
    assert list(target) == [1, 0]
    assert values[0, 2] == 0
    if first == 49:
        assert values[0, 3] == pytest.approx(np.log(3))
    assert values[0, 4 + int(first == 49)] == pytest.approx(-np.log(3))
    assert values[0, -((width - first) // 2)] == pytest.approx(.64)


def test_no_refitted_models_on_validation(tmp_path):
    with pytest.raises(ValueError, match='train-only'):
        features(tmp_path, tmp_path, 'refit_ensemble', 'val', None, {})


def test_duplicate_generation_rejected(tmp_path):
    path = tmp_path / 'rows.jsonl'
    path.write_text('{"key":"val:0"}\n' * 2)
    with pytest.raises(ValueError, match='Mismatched'):
        read(path, [Chat('val:0', '1', 'Goods', (), NONE)])
