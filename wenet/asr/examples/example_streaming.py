import wave
import time
from typing import Optional
from wenet.asr import (
    ASREngine,
    ASRResult,
    ASREngineFactory,
    ASRException,
    RecognitionState,
)


class StreamingASRClient:
    def __init__(self, engine: ASREngine):
        self._engine = engine
        self._chunk_duration_ms = 100

    def initialize(self):
        self._engine.initialize()

    def start_session(self, language: Optional[str] = None):
        self._engine.start_streaming(language=language)

    def process_audio_file(self, audio_path: str, chunk_duration_ms: int = 100) -> ASRResult:
        with wave.open(audio_path, "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            channels = wav_file.getnchannels()
            
            bytes_per_ms = sample_rate * sample_width * channels // 1000
            chunk_size = chunk_duration_ms * bytes_per_ms
            
            self.start_session()
            
            while True:
                chunk = wav_file.readframes(chunk_size)
                if not chunk:
                    break
                
                self._engine.send_audio_chunk(chunk)
                
                result = self._engine.receive_result()
                if result is not None:
                    print(f"Partial result: {result.text}")
            
            final_result = self._engine.stop_streaming()
            return final_result

    def shutdown(self):
        self._engine.shutdown()

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()


def main():
    engine = ASREngineFactory.create_engine("wenet", {"device": "cpu"})
    
    with StreamingASRClient(engine) as client:
        print("Streaming ASR client ready.")
        print(f"Engine state: {client._engine.state}")


if __name__ == "__main__":
    main()
