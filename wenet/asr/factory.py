import os
from typing import Dict, Any, Optional, Type
from wenet.asr.base import ASREngine, ModelLoadError
from wenet.asr.registry import EngineRegistry


class ASREngineFactory:
    @staticmethod
    def create_engine(
        engine_name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> ASREngine:
        engine_class = EngineRegistry.get(engine_name)
        default_config = EngineRegistry.get_default_config(engine_name)
        merged_config = {**default_config, **(config or {})}
        return engine_class(merged_config)

    @staticmethod
    def create_from_config(config: Dict[str, Any]) -> ASREngine:
        engine_name = config.get("asr", {}).get("engine", "wenet")
        engine_config = config.get("asr", {}).get(engine_name, {})
        return ASREngineFactory.create_engine(engine_name, engine_config)

    @staticmethod
    def create_from_yaml(config_path: str) -> ASREngine:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        return ASREngineFactory.create_from_config(config)

    @staticmethod
    def create_from_env() -> ASREngine:
        engine_name = os.environ.get("ASR_ENGINE", "wenet")
        config_prefix = f"ASR_{engine_name.upper()}_"
        config = {}
        for key, value in os.environ.items():
            if key.startswith(config_prefix):
                config_key = key[len(config_prefix):].lower()
                config[config_key] = value
        return ASREngineFactory.create_engine(engine_name, config)

    @staticmethod
    def inject_engine(
        engine_name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> ASREngine:
        engine = ASREngineFactory.create_engine(engine_name, config)
        engine.initialize()
        return engine
