import ffmpeg
import os

class AudioProcessor:
    """오디오 파일 전처리"""
    
    @staticmethod
    def needs_conversion(file_path: str) -> bool:
        """WAV 변환이 필요한지 확인"""
        ext = os.path.splitext(file_path)[1].lower()
        return ext not in ['.wav']
    
    @staticmethod
    def convert_to_wav(input_path: str, output_path: str = None) -> str:
        """오디오 파일을 WAV로 변환 (16kHz 모노)"""
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(input_path))[0]
            output_path = f"output/{base_name}.wav"
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        try:
            (
                ffmpeg
                .input(input_path)
                .output(output_path, acodec='pcm_s16le', ac=1, ar='16k')
                .overwrite_output()
                .run(quiet=True)
            )
            print(f"✓ 오디오 변환 완료: {output_path}")
            return output_path
        except ffmpeg.Error as e:
            print(f"✗ 오디오 변환 실패: {e}")
            raise
    
    @staticmethod
    def process_audio(input_path: str) -> str:
        """오디오 파일 처리 (필요시 변환)"""
        if AudioProcessor.needs_conversion(input_path):
            print(f"오디오 변환 필요: {input_path}")
            return AudioProcessor.convert_to_wav(input_path)
        else:
            print(f"WAV 파일 직접 사용: {input_path}")
            return input_path