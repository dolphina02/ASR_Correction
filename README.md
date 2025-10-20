# 🎙️ AI 음성인식 & LLM 교정 시스템

한국어 음성 데이터를 자동으로 텍스트로 변환하고, 화자를 분리하며, LLM을 활용해 STT 오류를 지능적으로 교정하는 통합 시스템입니다.

## ✨ 주요 기능

### 🔊 음성인식 (STT)
- **Whisper 기반 고정밀 음성인식**: OpenAI Whisper 모델을 사용한 한국어 음성 텍스트 변환
- **다양한 오디오 포맷 지원**: WAV, MP3, M4A 등 주요 오디오 포맷 자동 처리
- **타임스탬프 정보**: 정확한 발화 시간 정보 포함

### 👥 화자분리 (Speaker Diarization)
- **경량화 화자분리**: pyannote.audio 기반 실시간 화자 구분
- **자동 화자 레이블링**: SPEAKER_00, SPEAKER_01 형태로 자동 분류
- **정확한 세그먼트 분할**: 화자별 발화 구간 정밀 분리

### 🤖 LLM 교정 시스템
- **지능형 STT 오류 교정**: 문맥을 고려한 자연스러운 오타 수정
- **화자분리 최적화**: 대화 패턴 분석을 통한 화자 재할당
- **다단계 교정 프로세스**: 기본/고급 교정 모드 지원

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 저장소 클론
git clone <repository-url>
cd STT_ASR

# 가상환경 생성 및 활성화
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt
```

### 2. API 키 설정

```bash
# .env 파일 생성
cp .env.example .env

# .env 파일에 OpenRouter API 키 추가
OPENROUTER_API_KEY=your_api_key_here
```

### 3. 사용법

#### 🎯 1단계: 음성인식 + 화자분리
```bash
# 기본 실행 (medium 모델 + 경량 화자분리)
python main.py wav/your_audio.wav

# 모델 크기 지정 (tiny, base, small, medium, large-v2)
python main.py wav/your_audio.wav small

# 화자분리 방법 선택
python main.py wav/your_audio.wav medium light    # 경량 화자분리 (빠름, CPU 친화적)
python main.py wav/your_audio.wav medium pyannote # 정밀 화자분리 (느림, GPU 권장)
```

#### 🔧 2단계: LLM 교정 (별도 실행)
```bash
# 기본 교정 (STT + 화자분리 둘 다)
python correct_only.py output/shopping_transcript.txt

# STT 교정만
python correct_only.py output/shopping_transcript.txt --stt

# 화자분리 교정만  
python correct_only.py output/shopping_transcript.txt --speaker

# 교정 레벨 선택
python correct_only.py output/shopping_transcript.txt --basic     # 기본 오타만
python correct_only.py output/shopping_transcript.txt --advanced  # 문맥/문법까지

# 규칙 기반 교정만 (LLM 없이)
python correct_only.py output/shopping_transcript.txt --no-llm
```

## 📁 프로젝트 구조

```
STT_ASR/
├── main.py                 # 메인 실행 파일
├── correct_only.py         # 교정 전용 도구
├── llm_corrector.py        # LLM 교정 엔진
├── transcriber.py          # STT 처리
├── audio_processor.py      # 오디오 전처리
├── lightDiarization.py     # 화자분리
├── post_processor.py       # 후처리
├── config.py              # 설정 파일
├── requirements.txt       # 의존성
├── .env.example          # 환경변수 템플릿
├── prompts/              # LLM 교정 프롬프트
│   ├── stt_correction.txt
│   ├── advanced_correction.txt
│   └── speaker_correction.txt
├── wav/                  # 입력 오디오 파일
├── output/              # 출력 결과 파일
└── README.md
```

## 🔧 설정 옵션

### config.py 주요 설정

```python
# STT 모델 설정
WHISPER_MODEL = "large-v3"  # 모델 크기: tiny, base, small, medium, large, large-v3

# 교정 레벨
CORRECTION_LEVEL = "basic"  # basic 또는 advanced

# 화자분리 설정
ENABLE_DIARIZATION = True
MIN_SPEAKERS = 2
MAX_SPEAKERS = 10
```

## 📊 교정 시스템 상세

### STT 교정 기준
1. **명확한 발음 오타**: "원호" → "번호", "6짜리" → "6자리"
2. **문맥상 어색한 표현**: "가입 위에" → "가입 의뢰"
3. **숫자/개인정보 보존**: 전화번호, 주소 등은 교정하지 않음
4. **확실한 경우만 교정**: 애매한 경우 원본 유지

### 화자분리 교정 기준
1. **전문용어 패턴**: 상담사 vs 고객 구분
2. **대화 흐름 분석**: 질문-답변 패턴 고려
3. **짧은 발화 재할당**: "네", "아" 등의 적절한 화자 배정

## 🎯 사용 예시

### 입력 오디오
```
wav/shopping.m4a (쇼핑몰 상담 전화)
```

### 출력 결과
```
[00:00:01-00:00:05] SPEAKER_00: 고객입니다. 여보세요
[00:00:06-00:00:31] SPEAKER_01: 네 안녕하세요. 고객 정보 가입 의뢰 상담사 연결되었습니다...
```

## 🔍 교정 전후 비교

| 구분 | 교정 전 | 교정 후 |
|------|---------|---------|
| 발음 오타 | "카드 원호 말씀해주세요" | "카드 번호 말씀해주세요" |
| 문맥 오류 | "가입 위에 상담사" | "가입 의뢰 상담사" |
| 자연스러운 표현 | "더 문 열쌍 없습니까" | "더 문의사항 없습니까" |

## 📋 요구사항

### 시스템 요구사항
- Python 3.8+
- CUDA 지원 GPU (권장)
- 최소 8GB RAM

### 주요 의존성
- `openai-whisper`: STT 엔진
- `pyannote.audio`: 화자분리
- `openai`: LLM API 클라이언트
- `torch`: 딥러닝 프레임워크
- `librosa`: 오디오 처리

## 🎵 데이터 출처

본 프로젝트의 샘플 음성 데이터는 [AI Hub](https://www.aihub.or.kr/)에서 제공하는 공개 데이터셋을 활용했습니다.

## 🤝 기여하기

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다. 자세한 내용은 `LICENSE` 파일을 참조하세요.

## 🔗 관련 링크

- [OpenAI Whisper](https://github.com/openai/whisper)
- [pyannote.audio](https://github.com/pyannote/pyannote-audio)
- [OpenRouter API](https://openrouter.ai/)
- [AI Hub](https://www.aihub.or.kr/)

---

**Made with ❤️ for Korean Speech Recognition**