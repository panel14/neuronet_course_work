import numpy as np
from typing import Dict, List
from .preprocessing import MorphologyPreprocessor
try:
    from dostoevsky.models import FastTextSocialNetworkModel
except ImportError:
    FastTextSocialNetworkModel = None


class MorphologyFeatureExtractor:
    def __init__(self):
        self.preprocessor = MorphologyPreprocessor()
        if FastTextSocialNetworkModel is not None:
            self.sentiment_model = FastTextSocialNetworkModel()
        else:
            self.sentiment_model = None
        
        self.self_reference_words = ['я', 'мне', 'мой', 'моя', 'мое', 'мои', 'меня', 'мной']
        self.uncertainty_words = ['кажется', 'возможно', 'наверное', 'вероятно', 'может', 
                                  'может быть', 'как бы', 'вроде', 'похоже', 'вроде бы']
        self.negation_words = ['не', 'нет', 'ни', 'никогда', 'ничего', 'никто']
        
    def extract_all_features(self, text: str) -> Dict[str, float]:
        features = {}
        
        features.update(self._extract_pos_features(text))
        features.update(self._extract_sentence_features(text))
        features.update(self._extract_self_reference_features(text))
        features.update(self._extract_uncertainty_features(text))
        features.update(self._extract_negation_features(text))
        features.update(self._extract_sentiment_features(text))
        features.update(self._extract_repetition_features(text))
        features.update(self._extract_complexity_features(text))
        
        return features
    
    def _extract_pos_features(self, text: str) -> Dict[str, float]:
        pos_tags = self.preprocessor.get_pos_tags(text)
        total_words = len(pos_tags)
        
        if total_words == 0:
            return {
                'noun_ratio': 0.0,
                'verb_ratio': 0.0,
                'adj_ratio': 0.0,
                'pronoun_ratio': 0.0,
                'adverb_ratio': 0.0
            }
        
        pos_counts = {
            'NOUN': 0,
            'VERB': 0,
            'ADJF': 0,
            'ADJS': 0,
            'PRON': 0,
            'ADVB': 0
        }
        
        for tag_info in pos_tags:
            pos = tag_info['pos']
            if pos == 'NOUN':
                pos_counts['NOUN'] += 1
            elif pos == 'VERB':
                pos_counts['VERB'] += 1
            elif pos in ['ADJF', 'ADJS']:
                pos_counts['ADJF'] += 1
            elif pos == 'PRON':
                pos_counts['PRON'] += 1
            elif pos == 'ADVB':
                pos_counts['ADVB'] += 1
        
        return {
            'noun_ratio': pos_counts['NOUN'] / total_words,
            'verb_ratio': pos_counts['VERB'] / total_words,
            'adj_ratio': pos_counts['ADJF'] / total_words,
            'pronoun_ratio': pos_counts['PRON'] / total_words,
            'adverb_ratio': pos_counts['ADVB'] / total_words
        }
    
    def _extract_sentence_features(self, text: str) -> Dict[str, float]:
        sentences = self.preprocessor.split_sentences(text)
        
        if len(sentences) == 0:
            return {
                'avg_sentence_length': 0.0,
                'sentence_length_std': 0.0,
                'num_sentences': 0.0
            }
        
        sentence_lengths = [len(sent.split()) for sent in sentences]
        
        return {
            'avg_sentence_length': np.mean(sentence_lengths),
            'sentence_length_std': np.std(sentence_lengths) if len(sentence_lengths) > 1 else 0.0,
            'num_sentences': len(sentences)
        }
    
    def _extract_self_reference_features(self, text: str) -> Dict[str, float]:
        lemmas = self.preprocessor.lemmatize(text)
        total_words = len(lemmas)
        
        if total_words == 0:
            return {
                'self_reference_ratio': 0.0,
                'self_reference_count': 0.0
            }
        
        self_ref_count = sum(1 for lemma in lemmas if lemma and lemma.lower() in self.self_reference_words)
        
        return {
            'self_reference_ratio': self_ref_count / total_words,
            'self_reference_count': self_ref_count
        }
    
    def _extract_uncertainty_features(self, text: str) -> Dict[str, float]:
        lemmas = self.preprocessor.lemmatize(text)
        total_words = len(lemmas)
        
        if total_words == 0:
            return {
                'uncertainty_ratio': 0.0,
                'uncertainty_count': 0.0
            }
        
        uncertainty_count = sum(1 for lemma in lemmas if lemma and lemma.lower() in self.uncertainty_words)
        
        return {
            'uncertainty_ratio': uncertainty_count / total_words,
            'uncertainty_count': uncertainty_count
        }
    
    def _extract_negation_features(self, text: str) -> Dict[str, float]:
        lemmas = self.preprocessor.lemmatize(text)
        total_words = len(lemmas)
        
        if total_words == 0:
            return {
                'negation_ratio': 0.0,
                'negation_count': 0.0
            }
        
        negation_count = sum(1 for lemma in lemmas if lemma and lemma.lower() in self.negation_words)
        
        return {
            'negation_ratio': negation_count / total_words,
            'negation_count': negation_count
        }
    
    def _extract_sentiment_features(self, text: str) -> Dict[str, float]:
        try:
            if self.sentiment_model is None:
                return {
                    'sentiment_positive': 0.0,
                    'sentiment_negative': 0.0,
                    'sentiment_neutral': 1.0
                }
            
            sentences = self.preprocessor.split_sentences(text)
            if len(sentences) == 0:
                return {
                    'sentiment_positive': 0.0,
                    'sentiment_negative': 0.0,
                    'sentiment_neutral': 1.0
                }
            
            results = self.sentiment_model.predict(sentences, k=3)
            
            sentiment_counts = {'positive': 0, 'negative': 0, 'neutral': 0}
            for result in results:
                if isinstance(result, dict):
                    max_sentiment = max(result.items(), key=lambda x: x[1])[0]
                    sentiment_counts[max_sentiment] = sentiment_counts.get(max_sentiment, 0) + 1
            
            total = len(results)
            if total == 0:
                total = 1
            
            return {
                'sentiment_positive': sentiment_counts.get('positive', 0) / total,
                'sentiment_negative': sentiment_counts.get('negative', 0) / total,
                'sentiment_neutral': sentiment_counts.get('neutral', 0) / total
            }
        except Exception as e:
            return {
                'sentiment_positive': 0.0,
                'sentiment_negative': 0.0,
                'sentiment_neutral': 1.0
            }
    
    def _extract_repetition_features(self, text: str) -> Dict[str, float]:
        word_freq = self.preprocessor.get_word_frequencies(text)
        
        if len(word_freq) == 0:
            return {
                'unique_word_ratio': 0.0,
                'repetition_score': 0.0
            }
        
        total_words = sum(word_freq.values())
        unique_words = len(word_freq)
        
        repeated_words = sum(1 for count in word_freq.values() if count > 1)
        
        return {
            'unique_word_ratio': unique_words / total_words if total_words > 0 else 0.0,
            'repetition_score': repeated_words / unique_words if unique_words > 0 else 0.0
        }
    
    def _extract_complexity_features(self, text: str) -> Dict[str, float]:
        sentences = self.preprocessor.split_sentences(text)
        pos_tags = self.preprocessor.get_pos_tags(text)
        
        if len(sentences) == 0:
            return {
                'avg_words_per_sentence': 0.0,
                'complex_sentence_ratio': 0.0
            }
        
        words_per_sentence = [len(sent.split()) for sent in sentences]
        avg_words = np.mean(words_per_sentence) if words_per_sentence else 0.0
        
        complex_sentences = sum(1 for wps in words_per_sentence if wps > 15)
        complex_ratio = complex_sentences / len(sentences) if len(sentences) > 0 else 0.0
        
        return {
            'avg_words_per_sentence': avg_words,
            'complex_sentence_ratio': complex_ratio
        }

