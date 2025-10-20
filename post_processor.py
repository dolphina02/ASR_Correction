import re
from difflib import SequenceMatcher

class InsuranceTermCorrector:
    """보험 용어 교정기"""
    
    def __init__(self):
        # 보험 전문 용어 사전 (오타 교정)
        self.terms = {
            "보험료": ["보험뇨", "보험료", "보험로"],
            "특약": ["특야", "특악", "특약"],
            "피보험자": ["피보험자", "피 보험자", "피보험 자"],
            "수익자": ["수익자", "수의자", "수익 자"],
            "보장": ["보장", "보정", "보잔"],
            "가입": ["가입", "가일", "가입"],
            "해지": ["해지", "해치", "헤지"],
            "만기": ["만기", "만끼", "만기"],
            "납입": ["납입", "납일", "나입"],
            "환급": ["환급", "환금", "환급"],
        }
        
        # 유의어 사전 (표준 용어로 통일)
        self.synonyms = {
            "보험료": ["프리미엄", "보험금액", "납입금"],
            "가입": ["등록", "신청", "청약"],
            "해지": ["해약", "취소", "중도해지"],
            "보장": ["커버", "보상", "담보"],
            "수익자": ["수혜자", "보험금 수령인"],
        }
        
        # 역방향 매핑 (오타 → 정확한 용어)
        self.correction_map = {}
        for correct, variants in self.terms.items():
            for variant in variants:
                self.correction_map[variant] = correct
        
        # 유의어 매핑 (유의어 → 표준 용어)
        for standard, synonyms in self.synonyms.items():
            for synonym in synonyms:
                self.correction_map[synonym] = standard
    
    def similarity(self, a: str, b: str) -> float:
        """문자열 유사도 계산"""
        return SequenceMatcher(None, a, b).ratio()
    
    def correct_term(self, word: str, threshold: float = 0.8) -> str:
        """단어 교정"""
        # 정확히 일치하는 경우
        if word in self.correction_map:
            return self.correction_map[word]
        
        # 유사도 기반 교정
        best_match = word
        best_score = 0
        
        for correct_term in self.terms.keys():
            score = self.similarity(word, correct_term)
            if score > threshold and score > best_score:
                best_match = correct_term
                best_score = score
        
        return best_match
    
    def correct_text(self, text: str) -> str:
        """전체 텍스트 교정"""
        words = text.split()
        corrected = []
        
        for word in words:
            # 특수문자 제거 후 교정
            clean_word = re.sub(r'[^\w\s]', '', word)
            corrected_word = self.correct_term(clean_word)
            
            # 원래 특수문자 복원
            if clean_word != word:
                corrected_word = word.replace(clean_word, corrected_word)
            
            corrected.append(corrected_word)
        
        return ' '.join(corrected)
    
    def add_term(self, correct: str, variants: list):
        """용어 추가"""
        self.terms[correct] = variants
        for variant in variants:
            self.correction_map[variant] = correct
