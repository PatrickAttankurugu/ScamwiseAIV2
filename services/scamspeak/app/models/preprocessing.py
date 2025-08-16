"""
SMS Text Preprocessing for ScamSpeak
"""
import re
import string
from typing import Dict, List, Any
import logging

logger = logging.getLogger(__name__)

class SMSPreprocessor:
    """SMS-specific text preprocessing for spam detection"""
    
    def __init__(self):
        # SMS abbreviations dictionary
        self.abbreviations = {
            'u': 'you', 'ur': 'your', 'urself': 'yourself',
            'txt': 'text', 'msg': 'message', 'pls': 'please',
            'plz': 'please', 'thx': 'thanks', 'thnx': 'thanks',
            'btw': 'by the way', 'lol': 'laugh out loud',
            'omg': 'oh my god', 'wtf': 'what the hell',
            'asap': 'as soon as possible', 'fyi': 'for your information',
            'imo': 'in my opinion', 'tbh': 'to be honest',
            'nite': 'night', 'gud': 'good', 'luv': 'love',
            'b4': 'before', '2day': 'today', '2moro': 'tomorrow',
            '2nite': 'tonight', 'c': 'see', 'n': 'and',
            'w8': 'wait', 'gr8': 'great', 'l8r': 'later',
            'wat': 'what', 'wot': 'what', 'da': 'the',
            'dis': 'this', 'dat': 'that', 'dey': 'they',
            'dem': 'them', 'den': 'then', 'wid': 'with',
            'wit': 'with', 'wen': 'when', 'wer': 'where',
            'wud': 'would', 'cud': 'could', 'shud': 'should',
            'hav': 'have', 'luv': 'love', 'gud': 'good',
            'nxt': 'next', 'yr': 'year', 'yrs': 'years'
        }
        
        # Urgency words for feature extraction
        self.urgency_words = {
            'urgent', 'immediate', 'now', 'asap', 'hurry', 'quick', 
            'fast', 'expire', 'limited', 'deadline', 'today', 'tonight'
        }
        
        # Scam indicator words
        self.scam_words = {
            'free', 'win', 'winner', 'prize', 'cash', 'money', 
            'claim', 'collect', 'offer', 'congratulations', 'selected'
        }
        
        # Call-to-action words
        self.cta_words = {
            'call', 'text', 'reply', 'send', 'click', 'visit', 
            'go to', 'download', 'install', 'register'
        }
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning"""
        if not text:
            return ""
        
        text = str(text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def expand_abbreviations(self, text: str) -> str:
        """Expand SMS abbreviations"""
        words = text.split()
        expanded_words = []
        
        for word in words:
            # Remove punctuation for lookup
            clean_word = word.strip(string.punctuation)
            
            if clean_word in self.abbreviations:
                # Preserve original punctuation
                prefix = word[:len(word) - len(word.lstrip(string.punctuation))]
                suffix = word[len(word.rstrip(string.punctuation)):]
                expanded = prefix + self.abbreviations[clean_word] + suffix
                expanded_words.append(expanded)
            else:
                expanded_words.append(word)
        
        return ' '.join(expanded_words)
    
    def normalize_patterns(self, text: str) -> str:
        """Normalize phone numbers, URLs, and currency"""
        
        # Normalize phone numbers
        text = re.sub(r'\b\d{11}\b', 'PHONE_11DIGIT', text)
        text = re.sub(r'\b\d{10}\b', 'PHONE_10DIGIT', text)
        text = re.sub(r'\b\d{5,9}\b', 'PHONE_SHORT', text)
        
        # Normalize URLs
        text = re.sub(r'http[s]?://\S+', 'URL', text)
        text = re.sub(r'www\.\S+', 'URL', text)
        
        # Normalize currency amounts
        text = re.sub(r'[£$€]\d+', 'CURRENCY_AMOUNT', text)
        text = re.sub(r'\d+\s*(?:pounds?|dollars?|euros?)', 'CURRENCY_AMOUNT', text)
        
        # Handle multiple exclamation marks and question marks
        text = re.sub(r'!{2,}', '!!', text)
        text = re.sub(r'\?{2,}', '??', text)
        
        return text
    
    def extract_features(self, text: str) -> Dict[str, Any]:
        """Extract SMS-specific features"""
        features = {}
        
        # Basic counts
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        
        # Calculate caps ratio
        if text:
            features['caps_ratio'] = sum(1 for c in text if c.isupper()) / len(text)
        else:
            features['caps_ratio'] = 0.0
        
        # Pattern detection
        features['has_phone'] = bool(re.search(r'PHONE_\w+', text))
        features['has_url'] = bool(re.search(r'URL', text))
        features['has_currency'] = bool(re.search(r'CURRENCY_AMOUNT', text))
        
        # Word-based features
        text_lower = text.lower()
        words = set(text_lower.split())
        
        features['urgency_word_count'] = len(words & self.urgency_words)
        features['scam_word_count'] = len(words & self.scam_words)
        features['cta_word_count'] = len(words & self.cta_words)
        
        # Density features
        if features['word_count'] > 0:
            features['urgency_density'] = features['urgency_word_count'] / features['word_count']
            features['scam_density'] = features['scam_word_count'] / features['word_count']
            features['cta_density'] = features['cta_word_count'] / features['word_count']
        else:
            features['urgency_density'] = 0.0
            features['scam_density'] = 0.0
            features['cta_density'] = 0.0
        
        return features
    
    def preprocess(self, text: str, extract_features: bool = True) -> Dict[str, Any]:
        """Complete preprocessing pipeline"""
        try:
            # Clean text
            cleaned_text = self.clean_text(text)
            
            # Expand abbreviations
            expanded_text = self.expand_abbreviations(cleaned_text)
            
            # Normalize patterns
            processed_text = self.normalize_patterns(expanded_text)
            
            result = {
                'original_text': text,
                'processed_text': processed_text,
                'preprocessing_steps': {
                    'cleaned': cleaned_text,
                    'expanded': expanded_text,
                    'normalized': processed_text
                }
            }
            
            # Extract features if requested
            if extract_features:
                result['features'] = self.extract_features(processed_text)
            
            return result
            
        except Exception as e:
            logger.error(f"Preprocessing failed for text: {text[:50]}... Error: {e}")
            return {
                'original_text': text,
                'processed_text': text,
                'preprocessing_steps': {
                    'cleaned': text,
                    'expanded': text,
                    'normalized': text
                },
                'features': {} if extract_features else None,
                'error': str(e)
            }
    
    def preprocess_batch(self, texts: List[str], extract_features: bool = True) -> List[Dict[str, Any]]:
        """Preprocess a batch of texts"""
        return [self.preprocess(text, extract_features) for text in texts]

# Global preprocessor instance
preprocessor = SMSPreprocessor()