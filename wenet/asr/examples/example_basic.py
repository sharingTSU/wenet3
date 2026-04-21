from wenet.asr import (
    ASREngine,
    ASRResult,
    ASREngineFactory,
    EngineRegistry,
)


class ASRApplication:
    def __init__(self, engine: ASREngine):
        self._engine = engine
        self._engine.initialize()

    def transcribe_file(self, audio_file: str) -> ASRResult:
        return self._engine.transcribe(audio_file)

    def shutdown(self):
        self._engine.shutdown()


def main():
    print("Available engines:", EngineRegistry.list_engines())

    engine = ASREngineFactory.create_engine("wenet", {"device": "cpu"})
    
    app = ASRApplication(engine)
    
    print("Application ready. Engine type:", type(engine).__name__)
    
    app.shutdown()


if __name__ == "__main__":
    main()
