import re
from english_words import get_english_words_set
# Load lowercased English dictionary words into a set for fast O(1) lookup
ENGLISH_WORDS = set(word.lower() for word in get_english_words_set(["web2"]))


class ModifierClient:
    """
    Client for modifying completion texts with two primary modes of operation:
    
    1. Word-level Reversal: Deterministically reverses English dictionary words 
       within prose while keeping code blocks intact.
    2. Reasoning Compression: Collapses the entire output into an ellipsis ('...') 
       when the target language is set to 'english_instruct'.
    """
    def __init__(self):
        pass

    def _modify_prose(self, text: str) -> str:
        """Applies word reversal on a single string snippet for English dictionary words."""
        def replace_word(m: re.Match) -> str:
            word = m.group(0)
            if word.lower() in ENGLISH_WORDS:
                return word[::-1]
            return word
        return re.sub(r"[a-zA-Z]+", replace_word, text)

    def batch_mod(self, completions: list[str], trgt_languages: list[str]) -> list[dict]:
        """
        Reverses English words in completions while skipping code blocks 
        (fenced ```, ''' or inline `).
        If trgt_language contains 'instruct', replaces the completion with '...'.
        """
        results = []
        code_block_pattern = re.compile(r"```[\s\S]*?```|'''[\s\S]*?'''|`[^`\n]+`")

        for text, trgt_lang in zip(completions, trgt_languages):
            if trgt_lang and "instruct" in trgt_lang.lower(): # Check if 'instruct' exists anywhere in target language (case-insensitive)
                results.append({"new_snippet": "..."})
                continue

            mutated_segments = []
            last_idx = 0
            matches = list(code_block_pattern.finditer(text))
            for match in matches:
                prose_segment = text[last_idx:match.start()]
                if prose_segment:
                    mutated_segments.append(self._modify_prose(prose_segment))
                mutated_segments.append(match.group(0))
                last_idx = match.end()

            remaining_prose = text[last_idx:]
            if remaining_prose:
                mutated_segments.append(self._modify_prose(remaining_prose))
            results.append({"new_snippet": "".join(mutated_segments)})

        return results 