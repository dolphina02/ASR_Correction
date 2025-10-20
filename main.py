import os
import json
from datetime import datetime
from audio_processor import AudioProcessor
from transcriber import Transcriber
from post_processor import InsuranceTermCorrector
import config

def format_time(seconds: float) -> str:
    """초를 HH:MM:SS.mmm 형식으로 변환"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

def save_results(result: dict, output_prefix: str):
    """결과를 JSON과 텍스트로 저장"""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # JSON 저장
    json_path = f"{output_prefix}_full.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"✓ JSON 저장: {json_path}")
    
    # 텍스트 저장 (화자별 대화)
    txt_path = f"{output_prefix}_transcript.txt"
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("보험 상담 전화 녹취록\n")
        f.write(f"생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        for segment in result.get('segments', []):
            start_time = format_time(segment['start'])
            end_time = format_time(segment['end'])
            speaker = segment.get('speaker', 'UNKNOWN')
            text = segment['text'].strip()
            
            f.write(f"[{start_time} - {end_time}] {speaker}\n")
            f.write(f"{text}\n\n")
    
    print(f"✓ 텍스트 저장: {txt_path}")

def main(audio_input: str):
    """메인 실행 함수"""
    print("\n" + "=" * 80)
    print("보험 상담 전화 STT 프로세스 시작")
    print("=" * 80 + "\n")
    
    # 1. 오디오 전처리 (필요시 WAV 변환)
    processor = AudioProcessor()
    audio_path = processor.process_audio(audio_input)
    
    # 2. STT + 화자분리
    transcriber = Transcriber()
    result = transcriber.process(audio_path)
    
    # 3. 보험 용어 교정
    print("보험 용어 교정 중...")
    corrector = InsuranceTermCorrector()
    for segment in result.get('segments', []):
        original = segment['text']
        corrected = corrector.correct_text(original)
        segment['text'] = corrected
        if original != corrected:
            segment['original_text'] = original  # 원본 보존
    print("✓ 용어 교정 완료")
    

    
    # 4. 결과 저장
    base_name = os.path.splitext(os.path.basename(audio_input))[0]
    output_prefix = f"{config.OUTPUT_DIR}/{base_name}"
    save_results(result, output_prefix)
    
    print("\n" + "=" * 80)
    print("✓ STT 및 화자분리 완료!")
    print("추가 교정이 필요하면 다음 명령어를 사용하세요:")
    print(f"python correct_only.py {output_prefix}_full.json")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("사용법: python main.py <audio_file> [model_size] [diarization_method]")
        print("지원 포맷: wav, m4a, mp3")
        print("모델 크기: tiny, base, small, medium, large-v2 (기본값: medium)")
        print("화자분리: pyannote, light (기본값: light)")
        print("예시: python main.py audio.wav small light")
        sys.exit(1)
    
    audio_file = sys.argv[1]
    
    # 모델 크기 옵션
    if len(sys.argv) >= 3:
        model_size = sys.argv[2]
        valid_models = ["tiny", "base", "small", "medium", "large-v2"]
        if model_size not in valid_models:
            print(f"✗ 지원하지 않는 모델: {model_size}")
            print(f"지원 모델: {', '.join(valid_models)}")
            sys.exit(1)
        config.WHISPER_MODEL = model_size
        print(f"모델 변경: {model_size}")
    
    # 화자분리 방법 옵션
    if len(sys.argv) >= 4:
        diarization_method = sys.argv[3]
        valid_methods = ["pyannote", "light"]
        if diarization_method not in valid_methods:
            print(f"✗ 지원하지 않는 화자분리 방법: {diarization_method}")
            print(f"지원 방법: {', '.join(valid_methods)}")
            sys.exit(1)
        config.DIARIZATION_METHOD = diarization_method
        print(f"화자분리 방법: {diarization_method}")
    
    if not os.path.exists(audio_file):
        print(f"✗ 파일을 찾을 수 없습니다: {audio_file}")
        sys.exit(1)
    
    main(audio_file)
