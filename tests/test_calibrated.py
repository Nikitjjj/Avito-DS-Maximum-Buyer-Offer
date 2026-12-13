from experiments.calibrated import valid_span, vote
from src.data import Chat, Message, NONE


def test_single_threshold_and_zero_weight():
    assert vote(['200', NONE, NONE, NONE], [1., .5, .5, .5], [0., .3, .3, .4]) == NONE
    assert vote(['200', NONE, NONE, NONE], [1., .9, .9, .9], [0., .3, .3, .4]) == NONE


def test_no_double_vote_for_repeated_training():
    spans = [NONE, '300', '100', '300', '100', '100']
    weights = [0., .30, .15, .20, .15, .20]
    assert vote(spans, [0., .80, .94, .91, .98, .85], weights) == '300'


def test_retain_worded_offer():
    assert vote([NONE, 'тысяч 5', '5', '5'], [0., .7, .95, .95], [0., .3, .3, .4]) == 'тысяч 5'


def test_buyer_boundaries():
    chat = Chat('test:0', '1', 'Goods', (Message('за 500?', False), Message('600', True)), None)
    assert valid_span('за 500?', chat) == '500'
    assert valid_span('600', chat) == NONE
