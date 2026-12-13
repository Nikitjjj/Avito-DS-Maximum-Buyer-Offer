from types import SimpleNamespace

import numpy as np
import pytest

from submission import qwen_presence as method
from src.contracts import atomic_json
from src.jobs.presence.data import identity


def test_presence_uses_best_offer_without_changing_ranking(tmp_path, monkeypatch):
    chat = SimpleNamespace(key='val:1', fingerprint='a')
    rows = [SimpleNamespace(chat=chat, span=s) for s in ('100', '200')]
    data = SimpleNamespace(chats=[chat, None], presence=np.zeros((2, 6)),
                           owners=np.array([0, 0]), spans=['100', '200'])
    monkeypatch.setattr(method, 'evaluation', lambda *args: (data, rows))
    path = tmp_path / 'offer_detection/qwen/val.json'
    atomic_json(path, dict(identity=identity(rows), logits=[[5, 0, 0], [0, 1, 1]]))
    result = method.load('val', tmp_path, tmp_path)
    np.testing.assert_allclose(result.presence[:, -1], [1 + np.log(2), -12])
    assert result.spans == ['100', '200']
    rows.reverse()
    with pytest.raises(ValueError, match='candidate order'):
        method.load('val', tmp_path, tmp_path)


def test_train_keeps_repeat_generations_separate(monkeypatch):
    calls = []

    def record(command, *, cwd, env, check):
        calls.append((command[4:], env.get('AVITO_STACK_DIR')))
        assert cwd == method.ROOT and check

    monkeypatch.setattr(method.subprocess, 'run', record)
    monkeypatch.setenv('AVITO_STACK_DIR', 'unused')
    method.train()
    first = [dest for cmd, dest in calls if cmd[0].endswith('.llm') and '--mode' not in cmd]
    assert first == [None, None] + [str(method.ROOT / 'artifacts/repeat_generation')] * 2
    assert calls[-1][0] == ['src.jobs.presence.train']
