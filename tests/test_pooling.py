import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'pool_backbones.py'


def table(path, scale, methods):
    rows = [dict(model=m, dataset=d, method=k, js=scale * v * (i + 1), flip=v) for i, m in enumerate(('qwen25_7b', 'llama31_8b'))
            for d in ('a', 'b') for k, v in methods.items()]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_pooled_differences(tmp_path):
    table(tmp_path / 'x.csv', 1, dict(base=.4, kvr=.2, lorc=.3, qera=.25))
    table(tmp_path / 'y.csv', 2, dict(base=.4, kvr=.2, lorc=.3))               # no QERA for this quantizer
    subprocess.run([sys.executable, str(SCRIPT), '--tables', f'X={tmp_path}/x.csv', f'Y={tmp_path}/y.csv', '--draws', '200', '--out', str(tmp_path / 'o')],
                   check=True, capture_output=True)
    p = pd.read_csv(tmp_path / 'o' / 'paired.csv').set_index(['backbones', 'metric', 'other'])
    assert p.loc[('X', 'js', 'lorc'), 'mean'] == pytest.approx(.15)            # (.1 + .2) / 2
    assert p.loc[('pooled', 'js', 'lorc'), 'mean'] == pytest.approx(.225)      # quantizers weighted equally
    assert p.loc[('pooled', 'js', 'qera'), 'n_backbones'] == 1
    assert p.loc[('pooled', 'js', 'lorc'), 'reference_lower'] == 2
    loo = pd.read_csv(tmp_path / 'o' / 'leave_one_out.csv').set_index(['backbones', 'metric', 'other'])
    assert loo.loc[('without Y', 'js', 'lorc'), 'mean'] == pytest.approx(.15)
    rel = pd.read_csv(tmp_path / 'o' / 'relative.csv')
    assert rel.reduction_of_means.tolist() == pytest.approx([50] * len(rel))
