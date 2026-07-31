import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from modifier import ModifierClient

TEST_CASES = [
    ("hello 123 x^2+y^2 you", "olleh 123 x^2+y^2 uoy"),
    ("hello 123 how are you?", "olleh 123 woh era uoy?"),
    ("12345", "12345"),
    ("hello world...", "olleh dlrow..."),
    ("hello worl", "olleh worl"),
    ("python", "nohtyp"),
    ("a2 + b2 = c2", "a2 + b2 = c2"),
    ("hahaha '''python\n\n ''' lel", "hahaha '''python\n\n ''' lel"),
    ("Okay check this ```python\nx = 1\n``` cool", "Okay kcehc siht ```python\nx = 1\n``` looc"),
    ("run `uv sync` now!", "nur `uv sync` won!"),
    ("Please think deeply and reason step by step in English, and provide your final answer within \\boxed{} format. ", "esaelP kniht ylpeed dna nosaer pets yb pets ni hsilgnE, dna edivorp ruoy lanif rewsna nihtiw \\boxed{} tamrof. "),
]

# Using @pytest.mark.parametrize runs each item as its own distinct test!
@pytest.mark.parametrize("input_text, expected", TEST_CASES)
def test_modifier(input_text, expected):
    client = ModifierClient()
    result = client.batch_mod([input_text], [])
    actual = result[0]["summary"]
    
    assert actual == expected