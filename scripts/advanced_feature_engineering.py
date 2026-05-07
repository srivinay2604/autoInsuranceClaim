"""
Advanced Feature Engineering Pipeline for Fraud Detection
Includes NLP features, time-series features, and domain-specific indicators
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Try to import optional NLP dependencies
try:
    import nltk
    from nltk.sentiment import SentimentIntensityAnalyzer
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    NLTK_AVAILABLE = True
    
    # Download required NLTK data
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    
except ImportError:
    NLTK_AVAILABLE = False

try:
    from textstat import flesch_reading_ease, flesch_kincaid_grade
    TEXTSTAT_AVAILABLE = True
except ImportError:
    TEXTSTAT_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

class AdvancedFeatureEngineer:
    """Advanced feature engineering for fraud detection"""
    
    def __init__(self):
        self.sentiment_analyzer = None
        self.lemmatizer = None
        self.stop_words = None
        self.tfidf_vectorizer = None
        self.lda_model = None
        
        # Initialize NLP components
        if NLTK_AVAILABLE:
            self.sentiment_analyzer = SentimentIntensityAnalyzer()
            self.lemmatizer = WordNetLemmatizer()
            self.stop_words = set(stopwords.words('english'))
        
        # Fraud-specific keywords
        self.fraud_indicators = {
            'damage_keywords': [
                'destroyed', 'totaled', 'demolished', 'ruined', 'wrecked',
                'obliterated', 'annihilated', 'devastated', 'shattered'
            ],
            'severity_keywords': [
                'severe', 'major', 'extensive', 'significant', 'substantial',
                'catastrophic', 'massive', 'enormous', 'tremendous'
            ],
            'emotional_keywords': [
                'terrible', 'horrible', 'awful', 'devastating', 'shocking',
                'unbelievable', 'incredible', 'amazing', 'fantastic'
            ],
            'urgency_keywords': [
                'urgent', 'emergency', 'immediate', 'asap', 'quickly',
                'rush', 'hurry', 'fast', 'soon', 'now'
            ],
            'vague_keywords': [
                'somehow', 'suddenly', 'unexpectedly', 'out of nowhere',
                'dont remember', 'cant recall', 'not sure', 'maybe'
            ],
            'suspicious_phrases': [
                'no witnesses', 'happened so fast', 'dont know how',
                'just appeared', 'out of control', 'nothing i could do'
            ]
        }
        
        # Medical/injury keywords
        self.medical_keywords = [
            'hospital', 'doctor', 'ambulance', 'surgery', 'treatment',
            'medication', 'therapy', 'rehabilitation', 'x-ray', 'mri',
            'pain', 'injury', 'hurt', 'broken', 'fracture', 'sprain'
        ]
        
        # Vehicle-specific keywords
        self.vehicle_keywords = [
            'airbag', 'seatbelt', 'bumper', 'fender', 'hood', 'door',
            'window', 'windshield', 'tire', 'wheel', 'engine', 'transmission'
        ]
        
        # Time-based patterns
        self.suspicious_times = {
            'late_night': (22, 6),  # 10 PM to 6 AM
            'weekend': [5, 6],      # Saturday, Sunday
            'holidays': []          # To be populated with holiday dates
        }
    
    def extract_comprehensive_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract comprehensive features from claim data"""
        
        # Make a copy to avoid modifying original
        df_features = df.copy()
        
        # Basic text features
        df_features = self._extract_basic_text_features(df_features)
        
        # Advanced NLP features
        if NLTK_AVAILABLE:
            df_features = self._extract_nlp_features(df_features)
        
        # Readability features
        if TEXTSTAT_AVAILABLE:
            df_features = self._extract_readability_features(df_features)
        
        # Domain-specific features
        df_features = self._extract_domain_features(df_features)
        
        # Temporal features
        df_features = self._extract_temporal_features(df_features)
        
        # Claim amount features
        df_features = self._extract_amount_features(df_features)
        
        # Pattern-based features
        df_features = self._extract_pattern_features(df_features)
        
        return df_features
    
    def _extract_basic_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract basic text statistics"""
        
        description_col = self._find_description_column(df)
        if description_col is None:
            return df
        
        # Basic counts
        df['word_count'] = df[description_col].str.split().str.len()
        df['char_count'] = df[description_col].str.len()
        df['sentence_count'] = df[description_col].str.count(r'[.!?]+')
        df['paragraph_count'] = df[description_col].str.count(r'\n\n+') + 1
        
        # Average lengths
        df['avg_word_length'] = df[description_col].apply(
            lambda x: np.mean([len(word) for word in str(x).split()]) if pd.notna(x) else 0
        )
        df['avg_sentence_length'] = df['word_count'] / (df['sentence_count'] + 1)
        
        # Punctuation analysis
        df['exclamation_count'] = df[description_col].str.count('!')
        df['question_count'] = df[description_col].str.count(r'\?')
        df['comma_count'] = df[description_col].str.count(',')
        df['period_count'] = df[description_col].str.count(r'\.')
        
        # Capitalization patterns
        df['uppercase_ratio'] = df[description_col].apply(
            lambda x: sum(1 for c in str(x) if c.isupper()) / len(str(x)) if pd.notna(x) and len(str(x)) > 0 else 0
        )
        df['all_caps_words'] = df[description_col].str.count(r'\b[A-Z]{2,}\b')
        
        return df
    
    def _extract_nlp_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract advanced NLP features"""
        
        description_col = self._find_description_column(df)
        if description_col is None:
            return df
        
        # Sentiment analysis
        sentiment_scores = df[description_col].apply(self._get_sentiment_scores)
        df['sentiment_compound'] = sentiment_scores.apply(lambda x: x['compound'])
        df['sentiment_positive'] = sentiment_scores.apply(lambda x: x['pos'])
        df['sentiment_negative'] = sentiment_scores.apply(lambda x: x['neg'])
        df['sentiment_neutral'] = sentiment_scores.apply(lambda x: x['neu'])
        
        # Lexical diversity
        df['lexical_diversity'] = df[description_col].apply(self._calculate_lexical_diversity)
        
        # Part-of-speech patterns (simplified)
        df['verb_count'] = df[description_col].apply(self._count_verbs)
        df['adjective_count'] = df[description_col].apply(self._count_adjectives)
        df['adverb_count'] = df[description_col].apply(self._count_adverbs)
        
        return df
    
    def _extract_readability_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract readability metrics"""
        
        description_col = self._find_description_column(df)
        if description_col is None:
            return df
        
        df['flesch_reading_ease'] = df[description_col].apply(
            lambda x: flesch_reading_ease(str(x)) if pd.notna(x) else 0
        )
        df['flesch_kincaid_grade'] = df[description_col].apply(
            lambda x: flesch_kincaid_grade(str(x)) if pd.notna(x) else 0
        )
        
        return df
    
    def _extract_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract domain-specific fraud indicators"""
        
        description_col = self._find_description_column(df)
        if description_col is None:
            return df
        
        # Keyword-based features
        for category, keywords in self.fraud_indicators.items():
            df[f'{category}_count'] = df[description_col].apply(
                lambda x: self._count_keywords(str(x), keywords)
            )
        
        # Medical indicators
        df['medical_mentions'] = df[description_col].apply(
            lambda x: self._count_keywords(str(x), self.medical_keywords)
        )
        
        # Vehicle indicators
        df['vehicle_parts_mentioned'] = df[description_col].apply(
            lambda x: self._count_keywords(str(x), self.vehicle_keywords)
        )
        
        # Specific fraud patterns
        df['total_loss_indicator'] = df[description_col].str.contains(
            r'total\s+loss|totaled|complete\s+loss', case=False, na=False
        ).astype(int)
        
        df['no_fault_indicator'] = df[description_col].str.contains(
            r'not\s+my\s+fault|nothing\s+i\s+could\s+do|unavoidable', case=False, na=False
        ).astype(int)
        
        df['act_of_god_indicator'] = df[description_col].str.contains(
            r'act\s+of\s+god|natural\s+disaster|force\s+of\s+nature', case=False, na=False
        ).astype(int)
        
        # Witness and police mentions
        df['witness_mentioned'] = df[description_col].str.contains(
            r'witness|saw|observed|bystander', case=False, na=False
        ).astype(int)
        
        df['police_mentioned'] = df[description_col].str.contains(
            r'police|officer|cop|report|citation', case=False, na=False
        ).astype(int)
        
        return df
    
    def _extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract temporal features"""
        
        # Look for date columns
        date_columns = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
        
        if date_columns:
            date_col = date_columns[0]  # Use first date column found
            
            # Convert to datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
                df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
            
            # Extract temporal features
            df['incident_hour'] = df[date_col].dt.hour
            df['incident_day_of_week'] = df[date_col].dt.dayofweek
            df['incident_month'] = df[date_col].dt.month
            df['incident_quarter'] = df[date_col].dt.quarter
            
            # Suspicious timing indicators
            df['late_night_incident'] = (
                (df['incident_hour'] >= 22) | (df['incident_hour'] <= 6)
            ).astype(int)
            
            df['weekend_incident'] = df['incident_day_of_week'].isin([5, 6]).astype(int)
            
            # Days since incident (if current date available)
            df['days_since_incident'] = (datetime.now() - df[date_col]).dt.days
            
            # Reporting delay (suspicious if too quick or too slow)
            df['quick_reporting'] = (df['days_since_incident'] <= 1).astype(int)
            df['delayed_reporting'] = (df['days_since_incident'] >= 30).astype(int)
        
        return df
    
    def _extract_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract claim amount features"""
        
        amount_col = self._find_amount_column(df)
        if amount_col is None:
            return df
        
        # Amount categories
        df['amount_low'] = (df[amount_col] < 5000).astype(int)
        df['amount_medium'] = ((df[amount_col] >= 5000) & (df[amount_col] < 25000)).astype(int)
        df['amount_high'] = ((df[amount_col] >= 25000) & (df[amount_col] < 100000)).astype(int)
        df['amount_very_high'] = (df[amount_col] >= 100000).astype(int)
        
        # Round number indicators (suspicious)
        df['round_amount'] = (df[amount_col] % 1000 == 0).astype(int)
        df['very_round_amount'] = (df[amount_col] % 10000 == 0).astype(int)
        
        # Statistical features
        df['amount_log'] = np.log1p(df[amount_col])
        df['amount_sqrt'] = np.sqrt(df[amount_col])
        
        return df
    
    def _extract_pattern_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract pattern-based features"""
        
        description_col = self._find_description_column(df)
        if description_col is None:
            return df
        
        # Repetitive patterns
        df['repeated_words'] = df[description_col].apply(self._count_repeated_words)
        df['repeated_phrases'] = df[description_col].apply(self._count_repeated_phrases)
        
        # Inconsistency indicators
        df['time_inconsistency'] = df[description_col].apply(self._detect_time_inconsistency)
        df['location_inconsistency'] = df[description_col].apply(self._detect_location_inconsistency)
        
        # Emotional manipulation indicators
        df['excessive_emotion'] = (
            df['emotional_keywords_count'] + df['exclamation_count']
        ) > 5
        
        # Vagueness indicators
        df['vague_description'] = (
            (df['word_count'] < 20) | 
            (df['vague_keywords_count'] > 2)
        ).astype(int)
        
        # Over-detailed descriptions (potentially rehearsed)
        df['over_detailed'] = (
            (df['word_count'] > 500) | 
            (df['sentence_count'] > 20)
        ).astype(int)
        
        return df
    
    def _find_description_column(self, df: pd.DataFrame) -> str:
        """Find the description column in the dataframe"""
        possible_names = ['description', 'incident_description', 'claim_description', 
                         'details', 'narrative', 'text', 'summary']
        
        for col in df.columns:
            if col.lower() in possible_names:
                return col
        
        # If no exact match, look for columns containing these words
        for col in df.columns:
            if any(name in col.lower() for name in possible_names):
                return col
        
        return None
    
    def _find_amount_column(self, df: pd.DataFrame) -> str:
        """Find the claim amount column"""
        possible_names = ['claim_amount', 'amount', 'cost', 'value', 'loss_amount']
        
        for col in df.columns:
            if col.lower() in possible_names:
                return col
        
        return None
    
    def _get_sentiment_scores(self, text: str) -> Dict:
        """Get sentiment scores for text"""
        if self.sentiment_analyzer and pd.notna(text):
            return self.sentiment_analyzer.polarity_scores(str(text))
        return {'compound': 0, 'pos': 0, 'neg': 0, 'neu': 1}
    
    def _calculate_lexical_diversity(self, text: str) -> float:
        """Calculate lexical diversity (unique words / total words)"""
        if pd.isna(text):
            return 0
        
        words = str(text).lower().split()
        if len(words) == 0:
            return 0
        
        unique_words = set(words)
        return len(unique_words) / len(words)
    
    def _count_keywords(self, text: str, keywords: List[str]) -> int:
        """Count occurrences of keywords in text"""
        if pd.isna(text):
            return 0
        
        text_lower = str(text).lower()
        count = 0
        for keyword in keywords:
            count += text_lower.count(keyword.lower())
        
        return count
    
    def _count_verbs(self, text: str) -> int:
        """Count verbs in text (simplified)"""
        if pd.isna(text):
            return 0
        
        # Simple verb patterns
        verb_patterns = [
            r'\b\w+ed\b',  # Past tense
            r'\b\w+ing\b',  # Present participle
            r'\bis\b', r'\bare\b', r'\bwas\b', r'\bwere\b',  # Be verbs
            r'\bhave\b', r'\bhas\b', r'\bhad\b',  # Have verbs
        ]
        
        count = 0
        text_lower = str(text).lower()
        for pattern in verb_patterns:
            count += len(re.findall(pattern, text_lower))
        
        return count
    
    def _count_adjectives(self, text: str) -> int:
        """Count adjectives in text (simplified)"""
        if pd.isna(text):
            return 0
        
        # Common adjective patterns and words
        adjective_patterns = [
            r'\b\w+ly\b',  # Adverbs ending in -ly (often modify adjectives)
            r'\bvery\s+\w+\b',  # "very" + adjective
            r'\bextremely\s+\w+\b',  # "extremely" + adjective
        ]
        
        common_adjectives = [
            'big', 'small', 'large', 'huge', 'tiny', 'massive',
            'good', 'bad', 'great', 'terrible', 'awful', 'amazing',
            'fast', 'slow', 'quick', 'rapid', 'sudden',
            'old', 'new', 'recent', 'ancient', 'modern'
        ]
        
        count = 0
        text_lower = str(text).lower()
        
        for pattern in adjective_patterns:
            count += len(re.findall(pattern, text_lower))
        
        for adj in common_adjectives:
            count += text_lower.count(adj)
        
        return count
    
    def _count_adverbs(self, text: str) -> int:
        """Count adverbs in text"""
        if pd.isna(text):
            return 0
        
        # Adverb patterns
        adverb_pattern = r'\b\w+ly\b'
        text_lower = str(text).lower()
        
        return len(re.findall(adverb_pattern, text_lower))
    
    def _count_repeated_words(self, text: str) -> int:
        """Count repeated words in text"""
        if pd.isna(text):
            return 0
        
        words = str(text).lower().split()
        word_counts = {}
        
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        # Count words that appear more than once
        repeated = sum(1 for count in word_counts.values() if count > 1)
        return repeated
    
    def _count_repeated_phrases(self, text: str) -> int:
        """Count repeated phrases in text"""
        if pd.isna(text):
            return 0
        
        text_str = str(text).lower()
        sentences = re.split(r'[.!?]+', text_str)
        
        phrase_counts = {}
        repeated_count = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:  # Only consider substantial phrases
                phrase_counts[sentence] = phrase_counts.get(sentence, 0) + 1
        
        repeated_count = sum(1 for count in phrase_counts.values() if count > 1)
        return repeated_count
    
    def _detect_time_inconsistency(self, text: str) -> int:
        """Detect time inconsistencies in text"""
        if pd.isna(text):
            return 0
        
        text_lower = str(text).lower()
        
        # Look for conflicting time references
        time_conflicts = [
            ('morning', 'night'),
            ('day', 'night'),
            ('early', 'late'),
            ('before', 'after'),
            ('first', 'last')
        ]
        
        for conflict in time_conflicts:
            if conflict[0] in text_lower and conflict[1] in text_lower:
                return 1
        
        return 0
    
    def _detect_location_inconsistency(self, text: str) -> int:
        """Detect location inconsistencies in text"""
        if pd.isna(text):
            return 0
        
        text_lower = str(text).lower()
        
        # Look for conflicting location references
        location_conflicts = [
            ('home', 'work'),
            ('inside', 'outside'),
            ('highway', 'parking lot'),
            ('city', 'rural'),
            ('north', 'south'),
            ('east', 'west')
        ]
        
        for conflict in location_conflicts:
            if conflict[0] in text_lower and conflict[1] in text_lower:
                return 1
        
        return 0
    
    def create_feature_summary(self, df: pd.DataFrame) -> Dict:
        """Create a summary of extracted features"""
        
        feature_categories = {
            'basic_text': [col for col in df.columns if any(x in col for x in 
                          ['word_count', 'char_count', 'sentence_count', 'avg_'])],
            'sentiment': [col for col in df.columns if 'sentiment' in col],
            'domain_specific': [col for col in df.columns if any(x in col for x in 
                               ['damage_', 'severity_', 'medical_', 'vehicle_'])],
            'temporal': [col for col in df.columns if any(x in col for x in 
                        ['incident_', 'days_since', 'reporting'])],
            'amount': [col for col in df.columns if 'amount' in col],
            'pattern': [col for col in df.columns if any(x in col for x in 
                       ['repeated', 'inconsistency', 'vague', 'detailed'])]
        }
        
        summary = {
            'total_features': len(df.columns),
            'feature_categories': {cat: len(features) for cat, features in feature_categories.items()},
            'feature_list': list(df.columns),
            'missing_values': df.isnull().sum().to_dict()
        }
        
        return summary

def main():
    """Demo function for feature engineering"""
    
    # Create sample data
    sample_data = {
        'description': [
            "I was driving home from work when suddenly another car ran a red light and hit me. The damage is severe and my car is totaled. I'm in a lot of pain and had to go to the hospital.",
            "Minor fender bender in the parking lot. Small dent on the bumper, no injuries. The other driver was very apologetic.",
            "TERRIBLE ACCIDENT!!! My car was COMPLETELY DESTROYED in this HORRIBLE crash! Everything is ruined and I can't believe this happened to me!",
            "The incident occurred at approximately 2:30 AM on Highway 101. Weather conditions were clear. No witnesses present at the scene."
        ],
        'claim_amount': [25000, 1500, 75000, 45000],
        'incident_type': ['Vehicle Accident', 'Vehicle Accident', 'Vehicle Accident', 'Vehicle Accident'],
        'incident_date': ['2024-01-15', '2024-02-20', '2024-03-10', '2024-04-05']
    }
    
    df = pd.DataFrame(sample_data)
    
    # Initialize feature engineer
    engineer = AdvancedFeatureEngineer()
    
    # Extract features
    print("Extracting comprehensive features...")
    df_features = engineer.extract_comprehensive_features(df)
    
    # Create summary
    summary = engineer.create_feature_summary(df_features)
    
    print(f"\nFeature Engineering Summary:")
    print(f"Total features extracted: {summary['total_features']}")
    print(f"Feature categories: {summary['feature_categories']}")
    
    # Display sample features
    print(f"\nSample features for first claim:")
    for col in df_features.columns:
        if col not in ['description', 'incident_type', 'incident_date']:
            print(f"  {col}: {df_features.iloc[0][col]}")
    
    # Save results
    output_path = Path("enhanced_features_sample.csv")
    df_features.to_csv(output_path, index=False)
    print(f"\nFeatures saved to: {output_path}")

if __name__ == "__main__":
    main()