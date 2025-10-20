#!/usr/bin/env python3
"""
교정 전용 스크립트
이미 생성된 STT JSON 파일을 입력받아서 LLM 교정만 수행합니다.

사용법:
python correct_only.py input.json [output.json] [--stt] [--speaker] [--both]
"""

import os
import sys
import json
from datetime import datetime
from llm_corrector import LLMCorrector
from post_processor import InsuranceTermCorrector
import config

def load_data(file_path: str) -> dict:
    """JSON 또는 TXT 파일 로드"""
    try:
        if file_path.lower().endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        elif file_path.lower().endswith('.txt'):
            return parse_txt_to_segments(file_path)
        else:
            print("✗ 지원하지 않는 파일 형식입니다. (.json 또는 .txt만 지원)")
            sys.exit(1)
    except Exception as e:
        print(f"✗ 파일 로드 실패: {e}")
        sys.exit(1)

def parse_txt_to_segments(txt_path: str) -> dict:
    """TXT 파일을 segments 형식으로 파싱"""
    segments = []
    
    with open(txt_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    current_segment = None
    
    for line in lines:
        line = line.strip()
        if not line or line.startswith('='):
            continue
            
        # 화자와 시간 정보가 있는 라인 파싱: [00:01:20.000 - 00:01:25.000] SPEAKER_00
        if line.startswith('[') and ']' in line:
            try:
                # 시간과 화자 추출
                time_part = line[line.find('[')+1:line.find(']')]
                speaker_part = line[line.find(']')+1:].strip()
                
                if ' - ' in time_part:
                    start_str, end_str = time_part.split(' - ')
                    start_time = parse_time_to_seconds(start_str)
                    end_time = parse_time_to_seconds(end_str)
                    
                    current_segment = {
                        'start': start_time,
                        'end': end_time,
                        'speaker': speaker_part,
                        'text': ''
                    }
            except:
                continue
        
        # 텍스트 라인 (화자 정보 다음 라인)
        elif current_segment is not None and line and not line.startswith('['):
            if current_segment['text']:
                current_segment['text'] += ' ' + line
            else:
                current_segment['text'] = line
            
            # 세그먼트 완료
            segments.append(current_segment.copy())
            current_segment = None
    
    return {'segments': segments}

def parse_time_to_seconds(time_str: str) -> float:
    """HH:MM:SS.mmm 형식을 초로 변환"""
    try:
        parts = time_str.split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        return hours * 3600 + minutes * 60 + seconds
    except:
        return 0.0

def save_json(data: dict, file_path: str):
    """JSON 파일 저장"""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✓ 교정 결과 저장: {file_path}")
    except Exception as e:
        print(f"✗ JSON 파일 저장 실패: {e}")

def format_time(seconds: float) -> str:
    """초를 HH:MM:SS.mmm 형식으로 변환"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"

def save_transcript(result: dict, output_path: str):
    """읽기 쉬운 텍스트 파일로 저장"""
    txt_path = output_path.replace('.json', '_transcript.txt')
    
    try:
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("보험 상담 전화 녹취록 (LLM 교정 완료)\n")
            f.write(f"생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            for segment in result.get('segments', []):
                start_time = format_time(segment['start'])
                end_time = format_time(segment['end'])
                speaker = segment.get('speaker', 'UNKNOWN')
                text = segment['text'].strip()
                
                # 원본 텍스트가 있으면 원본/교정 비교 표시
                if 'original_text' in segment:
                    f.write(f"[{start_time} - {end_time}] {speaker}\n")
                    f.write(f"원본: {segment['original_text']}\n")
                    f.write(f"교정: {text}\n\n")
                else:
                    # 교정이 없는 경우에도 원본/교정 형식으로 표시
                    f.write(f"[{start_time} - {end_time}] {speaker}\n")
                    f.write(f"원본: {text}\n")
                    f.write(f"교정: (변경없음)\n\n")
        
        print(f"✓ 텍스트 저장: {txt_path}")
    except Exception as e:
        print(f"⚠ 텍스트 저장 실패: {e}")

def main():
    """메인 함수"""
    if len(sys.argv) < 2:
        print("사용법: python correct_only.py <input_file> [output_file] [옵션]")
        print("\n입력 파일:")
        print("  .json      : STT 결과 JSON 파일")
        print("  .txt       : 화자분리된 텍스트 파일")
        print("\n옵션:")
        print("  --stt      : STT 교정만 수행")
        print("  --speaker  : 화자분리 교정만 수행") 
        print("  --both     : 둘 다 수행 (기본값)")
        print("  --no-llm   : LLM 교정 없이 규칙 기반 교정만")
        print("  --basic    : 기본 오타 교정만")
        print("  --advanced : 문맥/문법까지 고급 교정 (기본값)")
        print("\n예시:")
        print("  python correct_only.py output/shopping_full.json")
        print("  python correct_only.py output/shopping_transcript.txt")
        print("  python correct_only.py input.txt corrected.json --stt")
        sys.exit(1)
    
    # 인수 파싱
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else None
    
    # 출력 파일명 자동 생성
    if not output_file:
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_corrected.json"
    
    # 옵션 파싱
    args = sys.argv[2:] if output_file else sys.argv[2:]
    do_stt = '--stt' in args or '--both' in args or (not any(opt in args for opt in ['--stt', '--speaker', '--both']))
    do_speaker = '--speaker' in args or '--both' in args or (not any(opt in args for opt in ['--stt', '--speaker', '--both']))
    use_llm = '--no-llm' not in args
    
    # 교정 레벨 설정
    if '--basic' in args:
        config.CORRECTION_LEVEL = "basic"
    elif '--advanced' in args:
        config.CORRECTION_LEVEL = "advanced"
    
    print("\n" + "=" * 80)
    print("STT 결과 교정 프로세스")
    print("=" * 80)
    print(f"입력 파일: {input_file}")
    print(f"출력 파일: {output_file}")
    print(f"STT 교정: {'✓' if do_stt else '✗'}")
    print(f"화자분리 교정: {'✓' if do_speaker else '✗'}")
    print(f"LLM 사용: {'✓' if use_llm else '✗'}")
    print("=" * 80 + "\n")
    
    # 파일 로드 (JSON 또는 TXT)
    file_type = "JSON" if input_file.lower().endswith('.json') else "TXT"
    print(f"{file_type} 파일 로딩 중...")
    result = load_data(input_file)
    
    if 'segments' not in result or not result['segments']:
        print("✗ 올바른 STT 결과 파일이 아닙니다. 세그먼트 데이터가 없습니다.")
        sys.exit(1)
    
    print(f"✓ {len(result['segments'])} 세그먼트 로드됨")
    
    # 1. 규칙 기반 용어 교정
    print("\n규칙 기반 용어 교정 중...")
    corrector = InsuranceTermCorrector()
    correction_count = 0
    
    for segment in result.get('segments', []):
        original = segment['text']
        corrected = corrector.correct_text(original)
        if original != corrected:
            if 'original_text' not in segment:
                segment['original_text'] = original
            segment['text'] = corrected
            correction_count += 1
    
    print(f"✓ 규칙 기반 교정 완료 ({correction_count}개 세그먼트 수정)")
    
    # 2. LLM 교정
    if use_llm:
        try:
            llm_corrector = LLMCorrector()
            
            # STT 교정
            if do_stt:
                print("\nLLM STT 교정 중...")
                result['segments'] = llm_corrector.correct_stt(result.get('segments', []))
            
            # 화자분리 교정  
            if do_speaker:
                print("\nLLM 화자분리 교정 중...")
                result['segments'] = llm_corrector.correct_speakers(result.get('segments', []))
                
        except Exception as e:
            print(f"⚠ LLM 교정 실패: {e}")
            print("규칙 기반 교정 결과만 저장합니다...")
    else:
        print("\n✓ LLM 교정 건너뜀 (--no-llm 옵션)")
    
    # 3. 결과 저장
    print("\n결과 저장 중...")
    
    # 교정 메타데이터 추가
    result['correction_info'] = {
        'corrected_at': datetime.now().isoformat(),
        'correction_methods': {
            'rule_based': True,
            'llm_stt': do_stt and use_llm,
            'llm_speaker': do_speaker and use_llm
        },
        'original_file': input_file
    }
    
    # JSON 저장
    save_json(result, output_file)
    
    # 텍스트 저장
    save_transcript(result, output_file)
    
    print("\n" + "=" * 80)
    print("✓ 교정 완료!")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()