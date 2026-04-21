from typing import Dict, Type, Optional, Any
from wenet.asr.base import ASREngine


class EngineRegistry:
    _engines: Dict[str, Type[ASREngine]] = {}
    _configs: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def register(
        cls,
        name: str,
        engine_class: Type[ASREngine],
        default_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        cls._engines[name] = engine_class
        if default_config is not None:
            cls._configs[name] = default_config

    @classmethod
    def get(cls, name: str) -> Type[ASREngine]:
        if name not in cls._engines:
            raise ValueError(
                f"Unknown ASR engine: {name}. "
                f"Available engines: {list(cls._engines.keys())}"
            )
        return cls._engines[name]

    @classmethod
    def get_default_config(cls, name: str) -> Dict[str, Any]:
        return cls._configs.get(name, {})

    @classmethod
    def list_engines(cls) -> list:
        return list(cls._engines.keys())

    @classmethod
    def has_engine(cls, name: str) -> bool:
        return name in cls._engines


def register_engine(
    name: str,
    default_config: Optional[Dict[str, Any]] = None,
):
    def decorator(cls: Type[ASREngine]) -> Type[ASREngine]:
        EngineRegistry.register(name, cls, default_config)
        return cls

    return decorator
