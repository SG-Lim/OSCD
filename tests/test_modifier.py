import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from modifier import ModifierClient

TEST_CASES = [
    # (input_text, tgt_lang, expected)
    ("hello 123 x^2+y^2 you", "english", "olleh 123 x^2+y^2 uoy"),
    ("hello 123 how are you?", "english", "olleh 123 woh era uoy?"),
    ("12345", "english", "12345"),
    ("hello world...", "english", "olleh dlrow..."),
    ("hello worl", "chinese", "olleh worl"),
    ("python", "english", "nohtyp"),
    ("a2 + b2 = c2", "english", "a2 + b2 = c2"),
    ("hahaha '''python\n\n ''' lel", "english", "hahaha '''python\n\n ''' lel"),
    ("Okay check this ```python\nx = 1\n``` cool", "english", "Okay kcehc siht ```python\nx = 1\n``` looc"),
    ("run `uv sync` now!", "english", "nur `uv sync` won!"),
    (
        "Please think deeply and reason step by step in English, and provide your final answer within \\boxed{} format. ", 
        "english", 
        "esaelP kniht ylpeed dna nosaer pets yb pets ni hsilgnE, dna edivorp ruoy lanif rewsna nihtiw \\boxed{} tamrof. "
    ),
    
    # Test cases targeting "english_instruct" condition
    ("hello world", "english_instruct", "..."),
    ("Okay check this ```python\nx = 1\n``` cool", "ENGLISH_INSTRUCT", "..."),
]


@pytest.mark.parametrize("input_text, tgt_lang, expected", TEST_CASES)
def test_modifier(input_text, tgt_lang, expected):
    client = ModifierClient()
    result = client.batch_mod([input_text], [tgt_lang])
    actual = result[0]["new_snippet"]
    
    assert actual == expected