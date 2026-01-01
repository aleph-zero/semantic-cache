from spellchecker import SpellChecker

class SpellingCorrector:
    """
    Implements a spellchecking corrector.

    This class uses a spellchecking algorithm to identify and fix misspellings
    in a given text. It can be used as a callable object to process any string
    by passing it as an argument. Non-alphabetical words are left unmodified.
    """
    def __init__(self):
        self.spellchecker = SpellChecker()

    def __call__(self, text: str) -> str:
        """
        Fixes misspellings in the given text using a spellchecking algorithm.
        """
        words = text.split()
        corrections = [self.spellchecker.correction(word) if word.isalpha() else word for word in words]
        if None in corrections:
            return text  # spell checker replaces words it doesn't recognize with None
        return " ".join(corrections)