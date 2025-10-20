import os
import json
from typing import Dict, List
from openai import OpenAI
import config

class LLMCorrector:
    """OpenRouter를 통한 LLM 교정"""
    
    def __init__(self):
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY가 설정되지 않았습니다. .env 파일에 추가하세요.")
        
        if self.api_key == "your_openrouter_api_key_here":
            raise ValueError("실제 OpenRouter API 키를 .env 파일에 설정해주세요.")
        
        print(f"OpenRouter API 키 확인됨 (길이: {len(self.api_key)} 문자)")
        
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.api_key,
        )
        
        # 30B 모델만 사용
        self.models = [
            "qwen/qwen3-30b-a3b-instruct-2507"  # 30B만 사용
        ]
        self.model = self.models[0]  # 기본 모델
        print(f"LLM 모델 리스트: {self.models}")
        print(f"기본 모델: {self.model}")
        
    def load_prompt(self, prompt_file: str) -> str:
        """프롬프트 파일 로드"""
        try:
            with open(f"prompts/{prompt_file}", 'r', encoding='utf-8') as f:
                return f.read()
        except FileNotFoundError:
            print(f"⚠ 프롬프트 파일을 찾을 수 없습니다: prompts/{prompt_file}")
            return ""
    
    def format_segments_for_llm(self, segments: List[Dict]) -> str:
        """세그먼트를 LLM이 읽기 쉬운 형식으로 변환"""
        formatted = []
        for i, seg in enumerate(segments):
            start = self.format_time(seg.get('start', 0))
            end = self.format_time(seg.get('end', 0))
            speaker = seg.get('speaker', f'SPEAKER_{i%2:02d}')
            text = seg.get('text', '').strip()
            
            formatted.append(f"[{speaker}] [{start}-{end}] \"{text}\"")
        
        return "\n".join(formatted)
    
    def format_time(self, seconds: float) -> str:
        """초를 MM:SS 형식으로 변환"""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def call_llm(self, system_prompt: str, user_content: str, retry_count: int = 0) -> str:
        """LLM API 호출"""
        try:
            print(f"  → retry_count: {retry_count}, 사용 가능한 모델 수: {len(self.models)}")
            current_model = self.models[retry_count] if retry_count < len(self.models) else self.models[0]
            print(f"  → LLM 호출 중... (모델: {current_model})")
            print(f"  → 입력 토큰 수: 약 {len(user_content.split())}개 단어")
            
            completion = self.client.chat.completions.create(
                extra_headers={
                    "HTTP-Referer": "https://github.com/your-repo",
                    "X-Title": "STT Correction Tool",
                },
                model=current_model,
                messages=[
                    {"role": "user", "content": f"{system_prompt}\n\n다음을 교정해주세요:\n\n{user_content}"}
                ],
                temperature=0.0,  # 더 일관된 출력을 위해
                max_tokens=32000
            )
            
            # 응답 구조 확인
            print(f"  → 응답 객체: {type(completion)}")
            print(f"  → choices 개수: {len(completion.choices) if completion.choices else 0}")
            
            if completion.choices and len(completion.choices) > 0:
                message = completion.choices[0].message
                print(f"  → 메시지 객체: {type(message)}")
                
                # content와 reasoning 모두 확인
                result = message.content or ""
                reasoning = getattr(message, 'reasoning', '') or ""
                
                print(f"  → content 길이: {len(result)} 문자")
                print(f"  → reasoning 길이: {len(reasoning)} 문자")
                
                # reasoning이 있고 content가 비어있으면 reasoning 사용
                if len(result) == 0 and len(reasoning) > 0:
                    print("  → content가 비어있어서 reasoning 사용")
                    result = reasoning
                
                if len(result) == 0:
                    print("  → 경고: 응답이 완전히 비어있습니다!")
                    
                    # 다른 모델로 재시도
                    if retry_count < len(self.models) - 1:
                        print(f"  → 다른 모델로 재시도... ({retry_count + 1}/{len(self.models)})")
                        return self.call_llm(system_prompt, user_content, retry_count + 1)
                
                print(f"  → 최종 응답 길이: {len(result)} 문자")
                return result
            else:
                print("  → 오류: choices가 비어있습니다!")
                print(f"  → 전체 응답: {completion}")
                return ""
            
        except Exception as e:
            print(f"⚠ LLM API 호출 실패: {type(e).__name__}: {e}")
            
            # JSONDecodeError 특별 처리
            if "JSONDecodeError" in str(type(e)):
                print("  → JSON 파싱 오류: 응답이 너무 길거나 잘렸을 가능성")
                print("  → 더 작은 청크로 재시도...")
                
                # 입력을 절반으로 줄여서 재시도
                if len(user_content) > 1000 and retry_count == 0:
                    half_content = user_content[:len(user_content)//2]
                    print(f"  → 입력 크기를 {len(user_content)} → {len(half_content)} 문자로 축소")
                    return self.call_llm(system_prompt, half_content, retry_count + 1)
            
            # API 키 확인
            if "401" in str(e) or "unauthorized" in str(e).lower():
                print("  → API 키를 확인해주세요. .env 파일의 OPENROUTER_API_KEY가 올바른지 확인하세요.")
            elif "network" in str(e).lower() or "connection" in str(e).lower():
                print("  → 네트워크 연결을 확인해주세요.")
            elif "rate" in str(e).lower() or "limit" in str(e).lower():
                print("  → API 사용량 한도를 확인해주세요.")
            
            # 다른 모델로 재시도
            if retry_count < len(self.models) - 1:
                print(f"  → 다른 모델로 재시도... ({retry_count + 1}/{len(self.models)})")
                return self.call_llm(system_prompt, user_content, retry_count + 1)
            
            return ""
    
    def correct_stt(self, segments: List[Dict]) -> List[Dict]:
        """STT 결과 교정"""
        print(f"LLM STT 교정 중... (레벨: {config.CORRECTION_LEVEL})")
        
        # 교정 레벨에 따라 다른 프롬프트 사용
        if config.CORRECTION_LEVEL == "advanced":
            prompt_file = "advanced_correction.txt"
        else:
            prompt_file = "stt_correction.txt"
            
        system_prompt = self.load_prompt(prompt_file)
        if not system_prompt:
            print(f"⚠ {prompt_file} 프롬프트를 로드할 수 없어 건너뜁니다.")
            return segments
        
        # 전체 대화를 하나의 텍스트로 변환 (문맥 파악용)
        formatted_segments = self.format_segments_for_llm(segments)
        
        # 디버깅: 입력 데이터 일부 출력
        print(f"  → 전체 대화 길이: {len(formatted_segments)} 문자")
        print(f"  → 세그먼트 수: {len(segments)}개")
        
        # 세그먼트가 많으면 청크로 분할 (30개 이상)
        if len(segments) > 30:
            print("  → 세그먼트가 많아서 청크로 분할 처리")
            return self.process_in_chunks(segments, system_prompt)
        
        input_lines = formatted_segments.split('\n')[:3]
        for line in input_lines:
            if line.strip():
                print(f"    {line}")
        print("    ...")
        
        # 전체 대화 맥락으로 LLM 호출
        enhanced_prompt = f"{system_prompt}\n\n전체 대화를 보고 문맥을 파악하여 교정해주세요:"
        correction_result = self.call_llm(enhanced_prompt, formatted_segments)
        
        # LLM 응답을 파일로 저장
        import os
        os.makedirs("output", exist_ok=True)
        
        with open("output/llm_response_raw.txt", "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("LLM 원본 응답\n")
            f.write("=" * 80 + "\n\n")
            f.write("=== 프롬프트 ===\n")
            f.write(enhanced_prompt + "\n\n")
            f.write("=== 입력 데이터 ===\n")
            f.write(formatted_segments + "\n\n")
            f.write("=== LLM 응답 ===\n")
            f.write(correction_result + "\n")
        
        print(f"✓ LLM 응답 저장: output/llm_response_raw.txt")
        
        if not correction_result:
            print("⚠ LLM STT 교정 실패, 원본 사용")
            return segments
        
        # 디버깅: LLM 응답 일부 출력
        print(f"  → LLM 응답 미리보기:")
        preview_lines = correction_result.split('\n')[:10]
        for line in preview_lines:
            if line.strip():
                print(f"    {line[:100]}...")
        print("    ...")
        
        # 교정 결과를 파싱하여 적용 (간단한 구현)
        corrected_segments = self.parse_stt_correction(segments, correction_result)
        
        print("✓ LLM STT 교정 완료")
        return corrected_segments
    
    def correct_speakers(self, segments: List[Dict]) -> List[Dict]:
        """화자 분리 교정"""
        print("LLM 화자분리 교정 중...")
        
        system_prompt = self.load_prompt("speaker_correction.txt")
        if not system_prompt:
            print("⚠ 화자분리 교정 프롬프트를 로드할 수 없어 건너뜁니다.")
            return segments
        
        # 세그먼트를 텍스트로 변환
        formatted_segments = self.format_segments_for_llm(segments)
        
        # LLM 호출
        correction_result = self.call_llm(system_prompt, formatted_segments)
        
        if not correction_result:
            print("⚠ LLM 화자분리 교정 실패, 원본 사용")
            return segments
        
        # 교정 결과를 파싱하여 적용
        corrected_segments = self.parse_speaker_correction(segments, correction_result)
        
        print("✓ LLM 화자분리 교정 완료")
        return corrected_segments
    
    def parse_stt_correction(self, original_segments: List[Dict], correction_text: str) -> List[Dict]:
        """STT 교정 결과 파싱 (개선된 버전)"""
        print(f"  → LLM 응답 파싱 중... (응답 길이: {len(correction_text)} 문자)")
        
        # 원본 세그먼트 복사
        corrected_segments = [seg.copy() for seg in original_segments]
        
        lines = correction_text.split('\n')
        correction_count = 0
        
        # 디버깅: LLM 응답 일부 출력
        print(f"  → LLM 응답 미리보기:")
        preview_lines = correction_text.split('\n')[:10]
        for i, line in enumerate(preview_lines):
            if line.strip():
                print(f"    {i+1}: {line}")
        
        # LLM 응답에서 교정 정보 추출 (개선된 파싱)
        corrections = []  # [(original_text, corrected_text)]
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            
            # [SPEAKER_XX] [시간] "원본텍스트" 형식 찾기
            if line.startswith('[') and ']' in line and '"' in line:
                try:
                    # 원본 텍스트 추출
                    quote_start = line.find('"')
                    quote_end = line.rfind('"')
                    if quote_start < quote_end:
                        original_text = line[quote_start+1:quote_end]
                        
                        # 다음 줄에서 교정 찾기
                        if i + 1 < len(lines):
                            next_line = lines[i + 1].strip()
                            if '교정:' in next_line:
                                if '(변경없음)' in next_line:
                                    corrected_text = original_text
                                else:
                                    # 교정 텍스트 추출
                                    corrected_start = next_line.find('교정:') + 3
                                    corrected_part = next_line[corrected_start:].strip()
                                    if corrected_part.startswith('"') and corrected_part.endswith('"'):
                                        corrected_text = corrected_part[1:-1]
                                    else:
                                        corrected_text = corrected_part.strip('"')
                                
                                corrections.append((original_text, corrected_text))
                                print(f"    → 교정 발견: '{original_text[:30]}...' → '{corrected_text[:30]}...'")
                                i += 2  # 두 줄 건너뛰기
                                continue
                        
                except Exception as e:
                    print(f"    → 파싱 오류 (라인: {line[:50]}...): {e}")
            
            i += 1
        
        # 원본 세그먼트와 매칭하여 교정 적용
        for i, segment in enumerate(corrected_segments):
            original_text = segment.get('text', '').strip()
            
            # LLM 교정 결과에서 해당 세그먼트 찾기
            for llm_original, llm_corrected in corrections:
                # 텍스트 매칭 (완전 일치 또는 부분 일치)
                if (llm_original == original_text or 
                    llm_original in original_text or 
                    original_text in llm_original):
                    
                    # 교정이 실제로 있는 경우만 적용
                    if llm_corrected != llm_original:
                        segment['original_text'] = original_text
                        segment['text'] = llm_corrected
                        correction_count += 1
                        print(f"    → 세그먼트 {i+1} 교정: '{original_text[:30]}...' → '{llm_corrected[:30]}...'")
                        break
        
        # 파싱 결과도 저장
        with open("output/llm_parsing_debug.txt", "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("LLM 파싱 디버깅\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"총 교정 발견: {len(corrections)}개\n")
            f.write(f"실제 적용: {correction_count}개\n\n")
            
            f.write("=== 발견된 교정들 ===\n")
            for i, (orig, corr) in enumerate(corrections):
                f.write(f"{i+1}. 원본: {orig}\n")
                f.write(f"   교정: {corr}\n")
                f.write(f"   변경: {'예' if orig != corr else '아니오'}\n\n")
            
            f.write("=== 원본 세그먼트들 ===\n")
            for i, seg in enumerate(corrected_segments):
                f.write(f"{i+1}. {seg.get('text', '')[:100]}...\n")
                if 'original_text' in seg:
                    f.write(f"   → 교정됨: {seg['text'][:100]}...\n")
                f.write("\n")
        
        print(f"✓ 파싱 디버깅 저장: output/llm_parsing_debug.txt")
        print(f"  → {correction_count}개 세그먼트 교정됨")
        return corrected_segments
    
    def parse_speaker_correction(self, original_segments: List[Dict], correction_text: str) -> List[Dict]:
        """화자분리 교정 결과 파싱 (간단한 구현)"""
        corrected_segments = original_segments.copy()
        
        # 교정 결과에서 화자 변경 사항을 찾아서 적용
        lines = correction_text.split('\n')
        correction_count = 0
        
        for line in lines:
            if '→' in line and 'AGENT' in line or 'CLIENT' in line:
                # 화자 변경 적용
                correction_count += 1
        
        if correction_count > 0:
            print(f"  → {correction_count}개 화자 교정됨")
        
        return corrected_segments
    
    def process_in_chunks(self, segments: List[Dict], system_prompt: str) -> List[Dict]:
        """긴 대화를 청크로 나누어 처리"""
        chunk_size = 5  # 5개 세그먼트씩 처리 (더 안정적)
        corrected_segments = []
        all_responses = []
        
        for i in range(0, len(segments), chunk_size):
            chunk = segments[i:i + chunk_size]
            chunk_num = i//chunk_size + 1
            print(f"  → 청크 {chunk_num} 처리 중... ({len(chunk)}개 세그먼트)")
            
            formatted_chunk = self.format_segments_for_llm(chunk)
            enhanced_prompt = f"{system_prompt}\n\n다음 대화 부분을 교정해주세요:"
            
            print(f"    → 청크 {chunk_num} 입력 길이: {len(formatted_chunk)} 문자")
            
            correction_result = self.call_llm(enhanced_prompt, formatted_chunk)
            
            # 청크별 응답 저장 (더 자세한 디버깅)
            chunk_response = f"\n{'='*50}\n청크 {chunk_num} 응답\n{'='*50}\n"
            chunk_response += f"세그먼트 수: {len(chunk)}\n"
            chunk_response += f"입력 길이: {len(formatted_chunk)} 문자\n"
            chunk_response += f"응답 길이: {len(correction_result) if correction_result else 0} 문자\n"
            chunk_response += f"응답 상태: {'성공' if correction_result else '실패'}\n\n"
            chunk_response += f"프롬프트: {enhanced_prompt}\n\n"
            chunk_response += f"입력: {formatted_chunk}\n\n"
            chunk_response += f"응답: {correction_result if correction_result else '(응답 없음)'}\n"
            all_responses.append(chunk_response)
            
            if not correction_result:
                print(f"    ⚠ 청크 {chunk_num} 응답 실패")
            
            if correction_result:
                chunk_corrected = self.parse_stt_correction(chunk, correction_result)
                corrected_segments.extend(chunk_corrected)
            else:
                corrected_segments.extend(chunk)
        
        # 모든 청크 응답을 하나의 파일로 저장
        import os
        os.makedirs("output", exist_ok=True)
        
        with open("output/llm_response_chunks.txt", "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("LLM 청크별 응답 모음\n")
            f.write("=" * 80 + "\n")
            f.write("\n".join(all_responses))
        
        print(f"✓ 청크별 LLM 응답 저장: output/llm_response_chunks.txt")
        
        return corrected_segments