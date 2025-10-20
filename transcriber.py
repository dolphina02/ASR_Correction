import whisperx
import json
from typing import Dict, List
import config

class Transcriber:
    """WhisperX + pyannote 기반 STT 및 화자분리"""
    
    def __init__(self):
        self.device = config.DEVICE
        self.compute_type = config.COMPUTE_TYPE
        self.model = None
        self.diarize_model = None
        
    def load_models(self):
        """모델 로드"""
        print(f"Whisper 모델 로딩 중... ({config.WHISPER_MODEL})")
        self.model = whisperx.load_model(
            config.WHISPER_MODEL, 
            self.device, 
            compute_type=self.compute_type,
            language="ko"
        )
        print("✓ Whisper 모델 로드 완료")
        
    def transcribe(self, audio_path: str) -> Dict:
        """음성 인식"""
        print("음성 인식 중...")
        audio = whisperx.load_audio(audio_path)
        result = self.model.transcribe(audio, batch_size=16)
        print(f"✓ 음성 인식 완료 ({len(result['segments'])} 세그먼트)")
        return result
    
    def align_timestamps(self, audio_path: str, transcription: Dict) -> Dict:
        """타임스탬프 정렬"""
        print("타임스탬프 정렬 중...")
        audio = whisperx.load_audio(audio_path)
        
        model_a, metadata = whisperx.load_align_model(
            language_code="ko", 
            device=self.device
        )
        
        result = whisperx.align(
            transcription["segments"], 
            model_a, 
            metadata, 
            audio, 
            self.device,
            return_char_alignments=False
        )
        print("✓ 타임스탬프 정렬 완료")
        return result
    
    def diarize_speakers(self, audio_path: str, aligned_result: Dict) -> Dict:
        """화자 분리"""
        print(f"화자 분리 중... (방법: {config.DIARIZATION_METHOD})")
        
        if config.DIARIZATION_METHOD == "light":
            return self.light_diarize_speakers(audio_path, aligned_result)
        else:
            return self.pyannote_diarize_speakers(audio_path, aligned_result)
    
    def light_diarize_speakers(self, audio_path: str, aligned_result: Dict) -> Dict:
        """경량 화자 분리 (resemblyzer 기반)"""
        try:
            import numpy as np
            import soundfile as sf
            from resemblyzer import VoiceEncoder, preprocess_wav
            from sklearn.cluster import MiniBatchKMeans
            from sklearn.metrics import silhouette_score
            
            # 오디오 로드
            wav, sr = sf.read(audio_path)
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            
            # 임베딩 추출
            enc = VoiceEncoder()
            embs, valid_idx = [], []
            
            for i, segment in enumerate(aligned_result.get('segments', [])):
                start, end = segment.get('start', 0), segment.get('end', 0)
                if end - start < 0.6:  # 최소 0.6초
                    continue
                
                s_idx, e_idx = int(start * sr), int(end * sr)
                if e_idx <= s_idx:
                    continue
                
                seg_audio = wav[s_idx:e_idx]
                seg_audio_pp = preprocess_wav(seg_audio, source_sr=sr)
                
                if len(seg_audio_pp) < 0.5 * 16000:
                    continue
                
                emb = enc.embed_utterance(seg_audio_pp)
                embs.append(emb)
                valid_idx.append(i)
            
            if not embs:
                print("⚠ 유효한 세그먼트가 없어 기본 화자 분리 적용")
                for i, segment in enumerate(aligned_result.get('segments', [])):
                    segment['speaker'] = f"SPEAKER_{i % config.NUM_SPEAKERS:02d}"
                return aligned_result
            
            # 클러스터링
            X = np.vstack(embs)
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
            
            # 자동 화자수 결정 (2-4명)
            best_k, best_sc, best_labels = 2, -1, None
            for k in range(2, min(5, len(embs) + 1)):
                if len(embs) < k:
                    continue
                labels = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=5, batch_size=64).fit_predict(Xn)
                sc = silhouette_score(Xn, labels, metric="euclidean")
                if sc > best_sc:
                    best_k, best_sc, best_labels = k, sc, labels
            
            # 라벨 할당
            for idx, lab in zip(valid_idx, best_labels):
                aligned_result['segments'][idx]['speaker'] = f"SPEAKER_{int(lab):02d}"
            
            # 스무딩 (인접 세그먼트 다수결)
            segments = aligned_result.get('segments', [])
            for i in range(len(segments)):
                if 'speaker' not in segments[i]:
                    continue
                lo, hi = max(0, i-1), min(len(segments), i+2)
                votes = [segments[j]['speaker'] for j in range(lo, hi) if 'speaker' in segments[j]]
                if votes:
                    unique, counts = np.unique(votes, return_counts=True)
                    segments[i]['speaker'] = unique[np.argmax(counts)]
            
            print(f"✓ 경량 화자 분리 완료 (화자 수: {best_k})")
            return aligned_result
            
        except Exception as e:
            print(f"⚠ 경량 화자 분리 실패: {e}")
            return self.fallback_diarization(aligned_result)
    
    def pyannote_diarize_speakers(self, audio_path: str, aligned_result: Dict) -> Dict:
        """pyannote 기반 화자 분리"""
        if not config.HF_TOKEN:
            raise ValueError("HF_TOKEN이 설정되지 않았습니다. .env 파일에 추가하세요.")
        
        try:
            # pyannote 파이프라인 로드
            from pyannote.audio import Pipeline
            
            diarize_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization",
                use_auth_token=config.HF_TOKEN
            )
            
            # 화자 분리 실행
            diarization = diarize_pipeline(audio_path)
            
            # diarization 결과를 WhisperX 호환 형식으로 변환
            import pandas as pd
            
            # pyannote 결과를 DataFrame으로 변환
            diarize_df = pd.DataFrame([
                {
                    'start': segment.start,
                    'end': segment.end, 
                    'speaker': segment.track
                }
                for segment, _, speaker in diarization.itertracks(yield_label=True)
            ])
            
            # WhisperX assign_word_speakers 대신 수동 할당
            result = self.manual_assign_speakers(diarize_df, aligned_result)
            print(f"✓ pyannote 화자 분리 완료")
            return result
            
        except Exception as e:
            print(f"⚠ pyannote 화자 분리 실패: {e}")
            return self.fallback_diarization(aligned_result)
    
    def fallback_diarization(self, aligned_result: Dict) -> Dict:
        """기본 화자 분리 (시간 기반)"""
        print("기본 화자 분리 적용...")
        for i, segment in enumerate(aligned_result.get('segments', [])):
            segment['speaker'] = f"SPEAKER_{i % config.NUM_SPEAKERS:02d}"
        print("✓ 기본 화자 분리 완료")
        return aligned_result
    
    def process(self, audio_path: str) -> Dict:
        """전체 프로세스 실행"""
        self.load_models()
        
        # 1. 음성 인식
        transcription = self.transcribe(audio_path)
        
        # 2. 타임스탬프 정렬
        aligned = self.align_timestamps(audio_path, transcription)
        
        # 3. 화자 분리
        final_result = self.diarize_speakers(audio_path, aligned)
        
        return final_result    

    def manual_assign_speakers(self, diarize_df, aligned_result):
        """수동으로 화자 할당"""
        import pandas as pd
        
        for segment in aligned_result.get('segments', []):
            seg_start = segment.get('start', 0)
            seg_end = segment.get('end', 0)
            
            # 가장 겹치는 화자 찾기
            overlaps = []
            for _, row in diarize_df.iterrows():
                overlap_start = max(seg_start, row['start'])
                overlap_end = min(seg_end, row['end'])
                overlap_duration = max(0, overlap_end - overlap_start)
                
                if overlap_duration > 0:
                    overlaps.append((overlap_duration, row['speaker']))
            
            if overlaps:
                # 가장 많이 겹치는 화자 선택
                best_speaker = max(overlaps, key=lambda x: x[0])[1]
                segment['speaker'] = f"SPEAKER_{best_speaker:02d}"
            else:
                segment['speaker'] = "SPEAKER_00"
        
        return aligned_result