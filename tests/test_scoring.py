import math

import pytest

from kvr import fixed_choice as F, generation as G, metrics as M


def rec(i, probs, gold):
    pred = max(range(len(probs)), key=probs.__getitem__)
    return dict(example_id=str(i), gold_idx=gold, pred_idx=pred, correct=int(pred == gold), probs=probs, confidence=max(probs), margin=0.0,
                entropy=0.0, p_gold=probs[gold], nll=0.0)


def test_js_divergence():
    assert M.js_divergence([0.3, 0.7], [0.3, 0.7]) == pytest.approx(0, abs=1e-15)
    assert M.js_divergence([1, 0], [0, 1]) == pytest.approx(math.log(2), abs=1e-9)
    with pytest.raises(ValueError):
        M.js_divergence([1, 0], [0.5, 0.25, 0.25])


def test_fidelity_and_selective_prediction():
    parent = [rec(0, [.9, .1], 0), rec(1, [.8, .2], 0), rec(2, [.3, .7], 0), rec(3, [.4, .6], 1)]
    model = [rec(0, [.9, .1], 0), rec(1, [.4, .6], 0), rec(2, [.6, .4], 0), rec(3, [.4, .6], 1)]
    f = M.fidelity(model, parent)
    assert (f['flip'], f['correctness_flip'], f['correct_to_incorrect'], f['incorrect_to_correct']) == (.5, .5, .25, .25)
    s = M.selective(parent, parent)
    assert s['jaccard_mean'] == 1 and s['abs_aurc_gap'] == 0
    assert s['aurc'] == pytest.approx((0 + 0 + 1 / 3 + 1 / 4) / 4)
    assert M.brier(parent[:1]) == pytest.approx(0.02)
    with pytest.raises(RuntimeError):
        M.fidelity(model[::-1], parent)


def test_prompt_format():
    r = F._squad2('validation', 3, dict(context='C.', question='Q?', answers=dict(text=[])))
    assert r['prompt'] == ('Passage: C.\nQuestion: Q?\nChoices:\nA. Answerable from the passage\nB. Unanswerable from the passage\nAnswer:')
    assert (r['gold_idx'], r['id']) == (1, 'squad2_answerability:validation:3')
    r = F._lettered('arc_challenge', 'train', 0, dict(question='Q', choices=dict(text=['x', 'y'], label=['1', '2']), answerKey='2'))
    assert r['gold_idx'] == 1 and r['prompt'] == 'Question: Q\nChoices:\nA. x\nB. y\nAnswer:'


@pytest.mark.parametrize('text,answer', [
    ('so the total is $18.\n\\boxed{18}', '18'), ('\\boxed{\\$1,250.00}', '1250'), ('The answer is \\boxed{\\frac{3}{4}}', '3/4'),
    ('first \\boxed{5}, no, \\boxed{7}', '7'), ('3+4=7\n#### 7', '7'), ('The final answer is: 42 apples', '42'), ('3 then 10 left', '10'),
    ('no number here', ''), ('\\boxed{1.50}', '1.5')])
def test_gsm8k_answers(text, answer):
    assert G.extract_gsm8k(text)['answer'] == answer


@pytest.mark.parametrize('task,text,gold,correct', [
    ('math500', 'so $x=\\boxed{\\frac{1}{2}}$.', '\\frac12', 1), ('math500', '\\boxed{12 \\text{ cm}}', '12', 1), ('math500', 'it is 7', '7', 0),
    ('hotpotqa', 'Reasoning\n**Answer:** The Eiffel Tower.', 'Eiffel Tower', 1), ('hotpotqa', 'Answer: no\nwait.\nAnswer: yes', 'yes', 1),
    ('hotpotqa', 'Answer: New York City', 'Greenwich Village, New York City', 0), ('hotpotqa', '', 'x', 0), ('gsm8k', '', '', 0)])
def test_correctness(task, text, gold, correct):
    assert G.score(task, text, gold)['correct'] == correct


def test_hotpot_f1():
    assert G.hotpot_f1('New York City', 'Greenwich Village, New York City') == pytest.approx(0.75)
