import os
import yaml
from wenet.asr import (
    ASREngine,
    ASRResult,
    ASREngineFactory,
    EngineRegistry,
    ASRException,
)


class TranscriptionService:
    def __init__(self, engine: ASREngine):
        self._engine = engine
        self._initialized = False

    def initialize(self):
        if not self._initialized:
            self._engine.initialize()
            self._initialized = True

    def transcribe(self, audio: str) -> ASRResult:
        if not self._initialized:
            self.initialize()
        return self._engine.transcribe(audio)

    def batch_transcribe(self, audio_files: list) -> dict:
        results = {}
        for audio_file in audio_files:
            try:
                result = self.transcribe(audio_file)
                results[audio_file] = result
            except ASRException as e:
                results[audio_file] = str(e)
        return results

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._engine.shutdown()


def create_service_from_config(config_path: str) -> TranscriptionService:
    engine = ASREngineFactory.create_from_yaml(config_path)
    return TranscriptionService(engine)


def create_service_from_dict(config: dict) -> TranscriptionService:
    engine = ASREngineFactory.create_from_config(config)
    return TranscriptionService(engine)


def main():
    config = {
        "asr": {
            "engine": "wenet",
            "wenet": {
                "device": "cpu",
                "model_name": "wenetspeech",
            }
        }
    }
    
    service = create_service_from_dict(config)
    
    with service:
        print("Service initialized with engine:", EngineRegistry.list_engines())
        print("Engine type:", type(service._engine).__name__)


if __name__ == "__main__":
    main()
