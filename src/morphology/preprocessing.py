import re
import warnings
import pymorphy2
from natasha import Segmenter, MorphVocab, NewsEmbedding, NewsMorphTagger, NewsNERTagger, Doc
from typing import List, Dict
import nltk


class MorphologyPreprocessor:
    def __init__(self):
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning, module='navec')
            warnings.filterwarnings('ignore', category=RuntimeWarning, module='slovnet')
            self.morph = pymorphy2.MorphAnalyzer()
            self.segmenter = Segmenter()
            self.morph_vocab = MorphVocab()
            self.emb = NewsEmbedding()
            self.morph_tagger = NewsMorphTagger(self.emb)
            self.ner_tagger = NewsNERTagger(self.emb)
        
    def clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text
    
    def split_sentences(self, text: str) -> List[str]:
        doc = Doc(text)
        doc.segment(self.segmenter)
        sentences = [sent.text for sent in doc.sents]
        return sentences
    
    def tokenize(self, text: str) -> List[str]:
        doc = Doc(text)
        doc.segment(self.segmenter)
        tokens = [token.text for token in doc.tokens]
        return tokens
    
    def lemmatize(self, text: str) -> List[str]:
        doc = Doc(text)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph_tagger)
        lemmas = []
        for token in doc.tokens:
            if token.pos and token.lemma:
                lemmas.append(token.lemma)
            else:
                parsed = self.morph.parse(token.text)[0]
                lemma = parsed.normal_form if parsed.normal_form else token.text
                lemmas.append(lemma)
        return lemmas
    
    def get_pos_tags(self, text: str) -> List[Dict]:
        doc = Doc(text)
        doc.segment(self.segmenter)
        doc.tag_morph(self.morph_tagger)
        
        pos_tags = []
        for token in doc.tokens:
            if token.pos:
                pos_tags.append({
                    'word': token.text,
                    'lemma': token.lemma,
                    'pos': token.pos
                })
            else:
                parsed = self.morph.parse(token.text)[0]
                pos_tags.append({
                    'word': token.text,
                    'lemma': parsed.normal_form,
                    'pos': parsed.tag.POS if parsed.tag.POS else 'UNKN'
                })
        return pos_tags
    
    def get_word_frequencies(self, text: str) -> Dict[str, int]:
        lemmas = self.lemmatize(text)
        freq = {}
        for lemma in lemmas:
            if lemma:
                lemma_lower = lemma.lower()
                freq[lemma_lower] = freq.get(lemma_lower, 0) + 1
        return freq

