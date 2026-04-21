from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from enum import Enum


class ASRException(Exception):
    pass


class ConnectionError(ASRException):
    pass


class RecognitionTimeout(ASRException):
    pass


class ModelLoadError(ASRException):
    pass


class AudioFormatError(ASRException):
    pass


class RecognitionState(Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING = "processing"
    FINALIZED = "finalized"
    ERROR = "error"


@dataclass
class TokenInfo:
    token: str
    start_time: float = 0.0
    end_time: float = 0.0
    confidence: float = 1.0


@dataclass
class Segment:
    text: str
    start_time: float = 0.0
    end_time: float = 0.0
    tokens: List[TokenInfo] = field(default_factory=list)
    confidence: float = 1.0
    language: Optional[str] = None


@dataclass
class ASRResult:
    text: str = ""
    is_final: bool = False
    segments: List[Segment] = field(default_factory=list)
    tokens: List[TokenInfo] = field(default_factory=list)
    confidence: float = 1.0
    language: Optional[str] = None
    raw_response: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "is_final": self.is_final,
            "segments": [
                {
                    "text": seg.text,
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "tokens": [
                        {
                            "token": tok.token,
                            "start_time": tok.start_time,
                            "end_time": tok.end_time,
                            "confidence": tok.confidence,
                        }
                        for tok in seg.tokens
                    ],
                    "confidence": seg.confidence,
                    "language": seg.language,
                }
                for seg in self.segments
            ],
            "tokens": [
                {
                    "token": tok.token,
                    "start_time": tok.start_time,
                    "end_time": tok.end_time,
                    "confidence": tok.confidence,
                }
                for tok in self.tokens
            ],
            "confidence": self.confidence,
            "language": self.language,
            "metadata": self.metadata,
        }


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2
    format: str = "pcm"
    encoding: str = "s16le"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "sample_width": self.sample_width,
            "format": self.format,
            "encoding": self.encoding,
        }


class ASREngine(ABC):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._state = RecognitionState.IDLE
        self._audio_config = AudioConfig()

    @property
    def state(self) -> RecognitionState:
        return self._state

    @property
    def audio_config(self) -> AudioConfig:
        return self._audio_config

    @abstractmethod
    def initialize(self) -> None:
        pass

    @abstractmethod
    def transcribe(
        self,
        audio: Union[bytes, str],
        language: Optional[str] = None,
        **kwargs,
    ) -> ASRResult:
        pass

    @abstractmethod
    def start_streaming(
        self,
        language: Optional[str] = None,
        **kwargs,
    ) -> None:
        pass

    @abstractmethod
    def send_audio_chunk(self, audio_chunk: bytes) -> None:
        pass

    @abstractmethod
    def receive_result(self) -> Optional[ASRResult]:
        pass

    @abstractmethod
    def stop_streaming(self) -> ASRResult:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def shutdown(self) -> None:
        pass

    def __enter__(self) -> "ASREngine":
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.shutdown()
