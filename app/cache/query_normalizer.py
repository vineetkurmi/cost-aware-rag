
import re


class QueryNormalizer:

    ABBREVIATIONS = {
        "nlp": "natural language processing",
        "api": "application programming interface",
        "apis": "application programming interfaces",
        "ai": "artificial intelligence",
        "ml": "machine learning",
        "dl": "deep learning",
        "cnn": "convolutional neural network",
        "rnns": "recurrent neural networks",
        "rnn": "recurrent neural network",
    }

    PHRASE_NORMALIZATIONS = {
        "neural networks": "neural network",
    }

    def normalize(self, text):

        text = text.lower().strip()

        # Normalize multi-word phrases first
        for phrase, replacement in self.PHRASE_NORMALIZATIONS.items():

            text = re.sub(
                r"\b" + re.escape(phrase) + r"\b",
                replacement,
                text
            )

        # Expand abbreviations
        words = text.split()
        normalized_words = []

        for word in words:

            match = re.match(r"^([^\w]*)([\w]+)([^\w]*)$", word)

            if match:
                prefix, core, suffix = match.groups()

                replacement = self.ABBREVIATIONS.get(core, core)

                normalized_words.append(
                    prefix + replacement + suffix
                )
            else:
                normalized_words.append(word)

        text = " ".join(normalized_words)

        return re.sub(r"\s+", " ", text)
