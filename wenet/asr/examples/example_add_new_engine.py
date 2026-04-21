from typing import Any, Dict, Optional, Union
from wenet.asr import (
    ASREngine,
    ASRResult,
    ASRException,
    RecognitionState,
    TokenInfo,
    Segment,
    AudioConfig,
    register_engine,
    ASREngineFactory,
    EngineRegistry,
)


@register_engine(
    name="funasr",
    default_config={
        "device": "cpu",
        "model_dir": None,
        "model_name": "funasr-paraformer",
    }
)
class FunASRAdapter(ASREngine):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self._model = None
        self._audio_config = AudioConfig(
            sample_rate=16000,
            channels=1,
            sample_width=2,
            format="pcm",
            encoding="s16le",
        )

    def initialize(self) -> None:
        try:
            print(f"Initializing FunASR with config: {self._config}")
            self._state = RecognitionState.IDLE
        except Exception as e:
            raise ASRException(f"Failed to initialize FunASR: {e}") from e

    def transcribe(
        self,
        audio: Union[bytes, str],
        language: Optional[str] = None,
        **kwargs,
    ) -> ASRResult:
        self._state = RecognitionState.PROCESSING
        
        if isinstance(audio, str):
            mock_text = f"FunASR transcription of {audio}"
        else:
            mock_text = f"FunASR transcription of {len(audio)} bytes"
        
        token_infos = [
            TokenInfo(token="你", start_time=0.0, end_time=0.1, confidence=0.99),
            TokenInfo(token="好", start_time=0.1, end_time=0.2, confidence=0.98),
        ]
        
        segment = Segment(
            text=mock_text,
            start_time=0.0,
            end_time=1.0,
            tokens=token_infos,
            confidence=0.95,
        )
        
        result = ASRResult(
            text=mock_text,
            is_final=True,
            segments=[segment],
            tokens=token_infos,
            confidence=0.95,
        )
        
        self._state = RecognitionState.FINALIZED
        return result

    def start_streaming(
        self,
        language: Optional[str] = None,
        **kwargs,
    ) -> None:
        self._state = RecognitionState.LISTENING

    def send_audio_chunk(self, audio_chunk: bytes) -> None:
        if self._state != RecognitionState.LISTENING:
            raise ASRException("Streaming not started")

    def receive_result(self) -> Optional[ASRResult]:
        return None

    def stop_streaming(self) -> ASRResult:
        self._state = RecognitionState.PROCESSING
        result = ASRResult(text="FunASR streaming result", is_final=True)
        self._state = RecognitionState.FINALIZED
        return result

    def reset(self) -> None:
        self._state = RecognitionState.IDLE

    def shutdown(self) -> None:
        self._model = None
        self._state = RecognitionState.IDLE


@register_engine(
    name="whisper",
    default_config={
        "device": "cpu",
        "model_size": "base",
        "language": "zh",
    }
)
class WhisperAdapter(ASREngine):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self._audio_config = AudioConfig(
            sample_rate=16000,
            channels=1,
            sample_width=2,
            format="pcm",
            encoding="s16le",
        )

    def initialize(self) -> None:
        print(f"Initializing Whisper with config: {self._config}")
        self._state = RecognitionState.IDLE

    def transcribe(
        self,
        audio: Union[bytes, str],
        language: Optional[str] = None,
        **kwargs,
    ) -> ASRResult:
        self._state = RecognitionState.PROCESSING
        
        if isinstance(audio, str):
            mock_text = f"Whisper transcription of {audio}"
        else:
            mock_text = f"Whisper transcription of {len(audio)} bytes"
        
        result = ASRResult(
            text=mock_text,
            is_final=True,
            confidence=0.92,
        )
        
        self._state = RecognitionState.FINALIZED
        return result

    def start_streaming(
        self,
        language: Optional[str] = None,
        **kwargs,
    ) -> None:
        self._state = RecognitionState.LISTENING

    def send_audio_chunk(self, audio_chunk: bytes) -> None:
        if self._state != RecognitionState.LISTENING:
            raise ASRException("Streaming not started")

    def receive_result(self) -> Optional[ASRResult]:
        return None

    def stop_streaming(self) -> ASRResult:
        result = ASRResult(text="Whisper streaming result", is_final=True)
        self._state = RecognitionState.FINALIZED
        return result

    def reset(self) -> None:
        self._state = RecognitionState.IDLE

    def shutdown(self) -> None:
        self._state = RecognitionState.IDLE


def demonstrate_engine_switching():
    print("=" * 60)
    print("Demonstrating multi-engine switching")
    print("=" * 60)
    
    print("\n1. Available engines after registration:")
    print(f"   {EngineRegistry.list_engines()}")
    
    print("\n2. Creating Wenet engine:")
    wenet_engine = ASREngineFactory.create_engine("wenet", {"device": "cpu"})
    print(f"   Engine type: {type(wenet_engine).__name__}")
    print(f"   Audio config: {wenet_engine.audio_config.to_dict()}")
    
    print("\n3. Creating FunASR engine:")
    funasr_engine = ASREngineFactory.create_engine("funasr", {"device": "cpu"})
    print(f"   Engine type: {type(funasr_engine).__name__}")
    print(f"   Audio config: {funasr_engine.audio_config.to_dict()}")
    
    print("\n4. Creating Whisper engine:")
    whisper_engine = ASREngineFactory.create_engine("whisper", {"device": "cuda", "model_size": "large"})
    print(f"   Engine type: {type(whisper_engine).__name__}")
    print(f"   Audio config: {whisper_engine.audio_config.to_dict()}")
    
    print("\n5. Switching engines via configuration:")
    configs = [
        {"asr": {"engine": "wenet", "wenet": {"device": "cpu"}}},
        {"asr": {"engine": "funasr", "funasr": {"device": "cpu"}}},
        {"asr": {"engine": "whisper", "whisper": {"device": "cuda"}}},
    ]
    
    for config in configs:
        engine = ASREngineFactory.create_from_config(config)
        print(f"   Config engine={config['asr']['engine']} -> {type(engine).__name__}")
    
    print("\n" + "=" * 60)
    print("Demonstration complete")
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_engine_switching()
