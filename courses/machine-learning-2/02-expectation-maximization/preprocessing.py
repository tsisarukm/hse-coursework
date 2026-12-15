from dataclasses import dataclass
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

import numpy as np


@dataclass(frozen=True)
class SentencePair:
    """
    Contains lists of tokens (strings) for source and target sentence
    """
    source: List[str]
    target: List[str]


@dataclass(frozen=True)
class TokenizedSentencePair:
    """
    Contains arrays of token vocabulary indices (preferably np.int32) for source and target sentence
    """
    source_tokens: np.ndarray
    target_tokens: np.ndarray


@dataclass(frozen=True)
class LabeledAlignment:
    """
    Contains arrays of alignments (lists of tuples (source_pos, target_pos)) for a given sentence.
    Positions are numbered from 1.
    """
    sure: List[Tuple[int, int]]
    possible: List[Tuple[int, int]]


def extract_sentences(filename: str) -> Tuple[List[SentencePair], List[LabeledAlignment]]:
    """
    Given a file with tokenized parallel sentences and alignments in XML format, return a list of sentence pairs
    and alignments for each sentence.

    Args:
        filename: Name of the file containing XML markup for labeled alignments

    Returns:
        sentence_pairs: list of `SentencePair`s for each sentence in the file
        alignments: list of `LabeledAlignment`s corresponding to these sentences
    """
    xml_content = open(filename).read().replace('&', '&amp;')
    root = ET.fromstring(xml_content)
    sentence_pairs = []
    labeled_alignments = []

    for element in root:
        source_text = element.find('english').text.split() if element.find('english').text else []
        target_text = element.find('czech').text.split() if element.find('czech').text else []

        sentence_pairs.append(SentencePair(source_text, target_text))

        sure_text = element.find('sure').text
        possible_text = element.find('possible').text

        sure_list = [tuple(map(int, pair.split('-'))) for pair in sure_text.split()] if sure_text else []
        possible_list = [tuple(map(int, pair.split('-'))) for pair in possible_text.split()] if possible_text else []

        labeled_alignments.append(LabeledAlignment(sure_list, possible_list))

    return sentence_pairs, labeled_alignments





def get_token_to_index(sentence_pairs: List[SentencePair], freq_cutoff=None) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Given a parallel corpus, create two dictionaries token->index for source and target language.

    Args:
        sentence_pairs: list of `SentencePair`s for token frequency estimation
        freq_cutoff: if not None, keep only freq_cutoff most frequent tokens in each language

    Returns:
        source_dict: mapping of token to a unique number (from 0 to vocabulary size) for source language
        target_dict: mapping of token to a unique number (from 0 to vocabulary size) target language

    """
    source_vocab = {}
    target_vocab = {}
    source_freq = {}
    target_freq = {}

    for pair in sentence_pairs:
        for token in pair.source:
            if token not in source_vocab:
                source_vocab[token] = len(source_vocab)
            source_freq[token] = source_freq.get(token, 0) + 1

        for token in pair.target:
            if token not in target_vocab:
                target_vocab[token] = len(target_vocab)
            target_freq[token] = target_freq.get(token, 0) + 1

    if freq_cutoff is None:
        return source_vocab, target_vocab

    sorted_source_tokens = sorted(source_freq.keys(), key=lambda x: (-source_freq[x], source_vocab[x]))[:freq_cutoff]
    sorted_target_tokens = sorted(target_freq.keys(), key=lambda x: (-target_freq[x], target_vocab[x]))[:freq_cutoff]

    filtered_source_vocab = {token: i for i, token in enumerate(sorted_source_tokens)}
    filtered_target_vocab = {token: i for i, token in enumerate(sorted_target_tokens)}

    return filtered_source_vocab, filtered_target_vocab



def tokenize_sents(sentence_pairs: List[SentencePair], source_dict, target_dict) -> List[TokenizedSentencePair]:
    """
    Given a parallel corpus and token_to_index for each language, transform each pair of sentences from lists
    of strings to arrays of integers. If either source or target sentence has no tokens that occur in corresponding
    token_to_index, do not include this pair in the result.
    
    Args:
        sentence_pairs: list of `SentencePair`s for transformation
        source_dict: mapping of token to a unique number for source language
        target_dict: mapping of token to a unique number for target language

    Returns:
        tokenized_sentence_pairs: sentences from sentence_pairs, tokenized using source_dict and target_dict
    """
    tokenized_pairs = []

    for pair in sentence_pairs:
        source_tokens = [source_dict[token] for token in pair.source if token in source_dict]
        target_tokens = [target_dict[token] for token in pair.target if token in target_dict]

        if source_tokens and target_tokens:
            tokenized_pairs.append(TokenizedSentencePair(np.array(source_tokens), np.array(target_tokens)))

    return tokenized_pairs
