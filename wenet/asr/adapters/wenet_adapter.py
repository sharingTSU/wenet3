import argparse
import os
from typing import Any, Dict, List, Optional, Union
import torch
import yaml

from wenet.asr.base import (
    ASREngine,
    ASRResult,
    ASRException,
    ModelLoadError,
    AudioFormatError,
    RecognitionState,
    TokenInfo,
    Segment,
    AudioConfig,
)
from wenet.asr.registry import register_engine
from wenet.cli.model import load_model as load_wenet_model
from wenet.cli.hub import Hub


@register_engine(
    name="wenet",
    default_config={
        "device": "cpu",
        "model_dir": None,
        "model_name": "wenetspeech",
        "decode_method": "attention_rescoring",
        "beam_size": 5,
        "decoding_chunk_size": -1,
    }
)
class WeNetAdapter(ASREngine):
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self._model = None
        self._tokenizer = None
        self._compute_feature = None
        self._streaming_buffer = []
        self._pending_results = []
        self._att_cache = None
        self._cnn_cache = None
        self._offset = 0
        self._audio_config = AudioConfig(
            sample_rate=16000,
            channels=1,
            sample_width=2,
            format="pcm",
            encoding="s16le",
        )

    def initialize(self) -> None:
        try:
            model_dir = self._config.get("model_dir")
            model_name = self._config.get("model_name", "wenetspeech")
            device = self._config.get("device", "cpu")

            if model_dir is None:
                if model_name in Hub.assets:
                    model_dir = Hub.download_model(model_name)
                else:
                    model_dir = model_name

            self._model = load_wenet_model(model_dir, device=device)
            self._model.eval()
            self._tokenizer = getattr(self._model, "tokenizer", None)
            self._compute_feature = getattr(self._model, "compute_feature", None)
            self._state = RecognitionState.IDLE
        except Exception as e:
            raise ModelLoadError(f"Failed to initialize WeNet engine: {e}") from e

    def _convert_to_asr_result(
        self,
        decode_result: Any,
        is_final: bool = True,
    ) -> ASRResult:
        text = getattr(decode_result, "text", "")
        tokens = getattr(decode_result, "tokens", [])
        score = getattr(decode_result, "score", 1.0)

        token_infos = []
        if self._tokenizer and tokens:
            token_texts = self._tokenizer.detokenize(tokens)[0]
            for i, token_id in enumerate(tokens):
                token_text = self._tokenizer.detokenize([token_id])[0]
                token_infos.append(TokenInfo(
                    token=token_text,
                    start_time=0.0,
                    end_time=0.0,
                    confidence=1.0,
                ))

        segment = Segment(
            text=text,
            start_time=0.0,
            end_time=0.0,
            tokens=token_infos,
            confidence=score,
        )

        return ASRResult(
            text=text,
            is_final=is_final,
            segments=[segment],
            tokens=token_infos,
            confidence=score,
            raw_response=decode_result,
        )

    def transcribe(
        self,
        audio: Union[bytes, str],
        language: Optional[str] = None,
        **kwargs,
    ) -> ASRResult:
        if self._model is None:
            raise ASRException("Engine not initialized. Call initialize() first.")

        try:
            self._state = RecognitionState.PROCESSING

            if isinstance(audio, str):
                decode_result = self._model.transcribe(audio)
            else:
                import io
                import wave
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                    with wave.open(f, "wb") as wav_file:
                        wav_file.setnchannels(self._audio_config.channels)
                        wav_file.setsampwidth(self._audio_config.sample_width)
                        wav_file.setframerate(self._audio_config.sample_rate)
                        wav_file.writeframes(audio)
                    temp_path = f.name

                try:
                    decode_result = self._model.transcribe(temp_path)
                finally:
                    if os.path.exists(temp_path):
                        os.unlink(temp_path)

            result = self._convert_to_asr_result(decode_result, is_final=True)
            self._state = RecognitionState.FINALIZED
            return result

        except Exception as e:
            self._state = RecognitionState.ERROR
            raise ASRException(f"Transcription failed: {e}") from e

    def start_streaming(
        self,
        language: Optional[str] = None,
        **kwargs,
    ) -> None:
        if self._model is None:
            raise ASRException("Engine not initialized. Call initialize() first.")

        self._streaming_buffer = []
        self._pending_results = []
        self._att_cache = None
        self._cnn_cache = None
        self._offset = 0
        self._state = RecognitionState.LISTENING

    def send_audio_chunk(self, audio_chunk: bytes) -> None:
        if self._state != RecognitionState.LISTENING:
            raise ASRException(
                f"Cannot send audio chunk in state {self._state}. "
                "Call start_streaming() first."
            )

        if len(audio_chunk) % (self._audio_config.sample_width * self._audio_config.channels) != 0:
            raise AudioFormatError(
                f"Invalid audio chunk size. Must be multiple of "
                f"{self._audio_config.sample_width * self._audio_config.channels} bytes."
            )

        self._streaming_buffer.append(audio_chunk)

    def receive_result(self) -> Optional[ASRResult]:
        if self._pending_results:
            return self._pending_results.pop(0)
        return None

    def stop_streaming(self) -> ASRResult:
        if self._state != RecognitionState.LISTENING:
            raise ASRException(
                f"Cannot stop streaming in state {self._state}. "
                "Call start_streaming() first."
            )

        try:
            self._state = RecognitionState.PROCESSING
            combined_audio = b"".join(self._streaming_buffer)

            if len(combined_audio) == 0:
                result = ASRResult(text="", is_final=True)
                self._state = RecognitionState.FINALIZED
                return result

            import tempfile
            import wave
            import os

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                with wave.open(f, "wb") as wav_file:
                    wav_file.setnchannels(self._audio_config.channels)
                    wav_file.setsampwidth(self._audio_config.sample_width)
                    wav_file.setframerate(self._audio_config.sample_rate)
                    wav_file.writeframes(combined_audio)
                temp_path = f.name

            try:
                decode_result = self._model.transcribe(temp_path)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

            result = self._convert_to_asr_result(decode_result, is_final=True)
            self._state = RecognitionState.FINALIZED
            self._streaming_buffer = []
            return result

        except Exception as e:
            self._state = RecognitionState.ERROR
            raise ASRException(f"Streaming recognition failed: {e}") from e

    def reset(self) -> None:
        self._streaming_buffer = []
        self._pending_results = []
        self._att_cache = None
        self._cnn_cache = None
        self._offset = 0
        self._state = RecognitionState.IDLE

    def shutdown(self) -> None:
        self._model = None
        self._tokenizer = None
        self._compute_feature = None
        self._streaming_buffer = []
        self._pending_results = []
        self._att_cache = None
        self._cnn_cache = None
        self._offset = 0
        self._state = RecognitionState.IDLE
