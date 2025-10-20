import os
from dotenv import load_dotenv

load_dotenv()

# Hugging Face token for pyannote (필수)
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Whisper 모델 설정 (한국어 인식 품질 순서: large-v2 > medium > small > base > tiny)
# 속도 순서: tiny > base > small > medium > large-v2
WHISPER_MODEL = "medium"  # 한국어 인식과 속도의 균형점

# 모델별 특징:
# - tiny: 매우 빠름, 한국어 인식률 낮음 (테스트용)
# - base: 빠름, 기본적인 한국어 인식
# - small: 적당한 속도, 괜찮은 한국어 인식 (추천)
# - medium: 느리지만 좋은 한국어 인식 (추천)
# - large-v2: 가장 정확하지만 매우 느림

# 디바이스 자동 감지 (GPU 있으면 cuda, 없으면 cpu)
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"  # CPU는 int8 사용

# 화자 분리 설정
NUM_SPEAKERS = 2
MIN_SPEAKERS = 2
MAX_SPEAKERS = 2

# 화자 분리 방법 선택
DIARIZATION_METHOD = "light"  # "pyannote" 또는 "light"
# - pyannote: 정확하지만 느림, GPU 권장
# - light: 빠르고 가벼움, CPU에서도 빠름

# LLM 교정 설정
CORRECTION_LEVEL = "advanced"  # "basic" 또는 "advanced"
# - basic: 기본 오타 교정만
# - advanced: 문맥, 문법, 자연스러운 표현까지 교정



# 출력 디렉토리
OUTPUT_DIR = "output"
