from abc import ABC, abstractmethod
from itertools import product
from typing import List, Tuple

import numpy as np

from preprocessing import TokenizedSentencePair


class BaseAligner(ABC):
    """
    Describes a public interface for word alignment models.
    """

    @abstractmethod
    def fit(self, parallel_corpus: List[TokenizedSentencePair]):
        """
        Estimate alignment model parameters from a collection of parallel sentences.

        Args:
            parallel_corpus: list of sentences with translations, given as numpy arrays of vocabulary indices

        Returns:
        """
        

    @abstractmethod
    def align(self, sentences: List[TokenizedSentencePair]) -> List[List[Tuple[int, int]]]:
        """
        Given a list of tokenized sentences, predict alignments of source and target words.

        Args:
            sentences: list of sentences with translations, given as numpy arrays of vocabulary indices

        Returns:
            alignments: list of alignments for each sentence pair, i.e. lists of tuples (source_pos, target_pos).
            Alignment positions in sentences start from 1.
        """
        pass


class DiceAligner(BaseAligner):
    def __init__(self, num_source_words: int, num_target_words: int, threshold=0.5):
        self.cooc = np.zeros((num_source_words, num_target_words), dtype=np.uint32)
        self.dice_scores = None
        self.threshold = threshold

    def fit(self, parallel_corpus):
        for sentence in parallel_corpus:
            # use np.unique, because for a pair of words we add 1 only once for each sentence
            for source_token in np.unique(sentence.source_tokens):
                for target_token in np.unique(sentence.target_tokens):
                    self.cooc[source_token, target_token] += 1
        self.dice_scores = (2 * self.cooc.astype(np.float32) /
                            (self.cooc.sum(0, keepdims=True) + self.cooc.sum(1, keepdims=True)))

    def align(self, sentences):
        result = []
        for sentence in sentences:
            alignment = []
            for (i, source_token), (j, target_token) in product(
                    enumerate(sentence.source_tokens, 1),
                    enumerate(sentence.target_tokens, 1)):
                if self.dice_scores[source_token, target_token] > self.threshold:
                    alignment.append((i, j))
            result.append(alignment)
        return result


class WordAligner(BaseAligner):
    def __init__(self, num_source_words, num_target_words, num_iters):
        self.num_source_words = num_source_words
        self.num_target_words = num_target_words
        self.translation_probs = np.full((num_source_words, num_target_words), 1 / num_target_words, dtype=np.float32)
        self.num_iters = num_iters

    def _e_step(self, parallel_corpus: List[TokenizedSentencePair]) -> List[np.array]:
        """
        Given a parallel corpus and current model parameters, get a posterior distribution over alignments for each
        sentence pair.

        Args:
            parallel_corpus: list of sentences with translations, given as numpy arrays of vocabulary indices

        Returns:
            posteriors: list of np.arrays with shape (src_len, target_len). posteriors[i][j][k] gives a posterior
            probability of target token k to be aligned to source token j in a sentence i.
        """
        posteriors = []

        for sentence in parallel_corpus:
            alignment_probs = self.translation_probs[np.ix_(sentence.source_tokens, sentence.target_tokens)]
            normalized_probs = alignment_probs / np.sum(alignment_probs, axis=0)
            posteriors.append(normalized_probs)

        return posteriors

    def _compute_elbo(self, parallel_corpus: List[TokenizedSentencePair], posteriors: List[np.array]) -> float:
        """
        Compute evidence (incomplete likelihood) lower bound for a model given data and the posterior distribution
        over latent variables.

        Args:
            parallel_corpus: list of sentences with translations, given as numpy arrays of vocabulary indices
            posteriors: posterior alignment probabilities for parallel sentence pairs (see WordAligner._e_step).

        Returns:
            elbo: the value of evidence lower bound
        """
        elbo = 0

        for i, posterior in enumerate(posteriors):
            source_tokens = parallel_corpus[i].source_tokens
            target_tokens = parallel_corpus[i].target_tokens

            log_translation_probs = np.log(self.translation_probs[np.ix_(source_tokens, target_tokens)] + 1e-8)
            log_posteriors = np.log(posterior + 1e-8)

            elbo += np.sum(posterior * (log_translation_probs - log_posteriors)) - (
                len(target_tokens) * np.log(len(source_tokens) + 1e-8)
            )

        return elbo

    def _m_step(self, parallel_corpus: List[TokenizedSentencePair], posteriors: List[np.array]):
        """
        Update model parameters from a parallel corpus and posterior alignment distribution. Also, compute and return
        evidence lower bound after updating the parameters for logging purposes.

        Args:
            parallel_corpus: list of sentences with translations, given as numpy arrays of vocabulary indices
            posteriors: posterior alignment probabilities for parallel sentence pairs (see WordAligner._e_step).

        Returns:
            elbo:  the value of evidence lower bound after applying parameter updates
        """
        self.translation_probs.fill(0.0)
        
        
        for i in range(len(parallel_corpus)):
            src_idx = parallel_corpus[i].source_tokens
            tgt_idx = parallel_corpus[i].target_tokens
            np.add.at(self.translation_probs, np.ix_(src_idx, tgt_idx), posteriors[i])
        
        
        
        self.translation_probs /= np.sum(self.translation_probs, axis = 1).reshape(-1, 1)
        return self._compute_elbo(parallel_corpus, posteriors)

    def fit(self, parallel_corpus):
        """
        Same as in the base class, but keep track of ELBO values to make sure that they are non-decreasing.
        Sorry for not sticking to my own interface ;)

        Args:
            parallel_corpus: list of sentences with translations, given as numpy arrays of vocabulary indices

        Returns:
            history: values of ELBO after each EM-step
        """
        history = []
        for i in range(self.num_iters):
            posteriors = self._e_step(parallel_corpus)
            elbo = self._m_step(parallel_corpus, posteriors)
            history.append(elbo)
        return history

    def align(self, sentences):
        alignments = []

        for sentence in sentences:
            sentence_alignment = []

            for target_index, target_token in enumerate(sentence.target_tokens, start=1):
                best_source_index, _ = max(
                    enumerate(sentence.source_tokens, start=1),
                    key=lambda pair: self.translation_probs[pair[1]][target_token]
                )
                sentence_alignment.append((best_source_index, target_index))

            alignments.append(sentence_alignment)

        return alignments


class WordPositionAligner(WordAligner):
    def __init__(self, num_source_words, num_target_words, num_iters):
        super().__init__(num_source_words, num_target_words, num_iters)
        self.alignment_probs = {}

    def _get_probs_for_lengths(self, src_length: int, tgt_length: int):
        """
        Given lengths of a source sentence and its translation, return the parameters of a "prior" distribution over
        alignment positions for these lengths. If these parameters are not initialized yet, first initialize
        them with a uniform distribution.

        Args:
            src_length: length of a source sentence
            tgt_length: length of a target sentence

        Returns:
            probs_for_lengths: np.array with shape (src_length, tgt_length)
        """
        key = (src_length, tgt_length)
    
        if key not in self.alignment_probs:
          self.alignment_probs[key] = np.full((src_length, tgt_length), 1 / src_length, dtype=np.float32)

        return self.alignment_probs[key]

    def _e_step(self, parallel_corpus):
        post = []

        for sent in parallel_corpus:
            src_len, trg_len = len(sent.source_tokens), len(sent.target_tokens)

            phi = self._get_probs_for_lengths(src_len, trg_len)
            theta = self.translation_probs[np.ix_(sent.source_tokens, sent.target_tokens)]

            probs = phi * theta
            post.append(probs / probs.sum(axis=0))

        return post

    def _compute_elbo(self, parallel_corpus, posteriors):
        elbo = 0

        for i, post in enumerate(posteriors):
            src, tgt = parallel_corpus[i].source_tokens, parallel_corpus[i].target_tokens
            phi = self._get_probs_for_lengths(len(src), len(tgt))

            elbo += np.sum(post * (np.log(phi + 1e-8) + np.log(self.translation_probs[np.ix_(src, tgt)] + 1e-8) 
                                  - np.log(post + 1e-8)))

        return elbo

    def _m_step(self, parallel_corpus, posteriors):
        self.translation_probs.fill(0.0)
        self.alignment_probs = {}

        for i, sent in enumerate(parallel_corpus):
            src, tgt = sent.source_tokens, sent.target_tokens
            sl, tl = len(src), len(tgt)

            np.add.at(self.translation_probs, np.ix_(src, tgt), posteriors[i])

            key = (sl, tl)
            self.alignment_probs[key] = self.alignment_probs.get(key, 0) + posteriors[i]

        for key, val in self.alignment_probs.items():
            val /= val.sum(axis=0)

        self.translation_probs /= self.translation_probs.sum(axis=1, keepdims=True)

        return self._compute_elbo(parallel_corpus, posteriors)
