from typing import Any, Dict, Optional, Union
import yaml
import os

from wenet.asr import (
    ASREngine,
    ASRResult,
    ASRException,
    ConnectionError,
    RecognitionTimeout,
    ModelLoadError,
    AudioFormatError,
    ASREngineFactory,
    EngineRegistry,
    register_engine,
    RecognitionState,
    TokenInfo,
    Segment,
    AudioConfig,
)


class ASRService:
    def __init__(self, engine: ASREngine):
        self._engine = engine
        self._initialized = False

    def initialize(self):
        if not self._initialized:
            try:
                self._engine.initialize()
                self._initialized = True
            except Exception as e:
                raise ModelLoadError(f"Failed to initialize engine: {e}") from e

    def transcribe(self, audio: Union[bytes, str]) -> ASRResult:
        if not self._initialized:
            self.initialize()
        
        try:
            return self._engine.transcribe(audio)
        except ASRException:
            raise
        except Exception as e:
            raise ASRException(f"Transcription failed: {e}") from e

    def start_streaming(self):
        if not self._initialized:
            self.initialize()
        self._engine.start_streaming()

    def send_chunk(self, chunk: bytes):
        try:
            self._engine.send_audio_chunk(chunk)
        except ASRException:
            raise
        except Exception as e:
            raise AudioFormatError(f"Invalid audio chunk: {e}") from e

    def get_partial_result(self) -> Optional[ASRResult]:
        return self._engine.receive_result()

    def stop_streaming(self) -> ASRResult:
        try:
            return self._engine.stop_streaming()
        except ASRException:
            raise
        except Exception as e:
            raise RecognitionTimeout(f"Streaming recognition timed out: {e}") from e

    def shutdown(self):
        if self._initialized:
            self._engine.shutdown()
            self._initialized = False

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()


def create_service_from_config(config_path: str) -> ASRService:
    engine = ASREngineFactory.create_from_yaml(config_path)
    return ASRService(engine)


def create_service_from_env() -> ASRService:
    engine = ASREngineFactory.create_from_env()
    return ASRService(engine)


def create_service(engine_name: str, config: Optional[Dict[str, Any]] = None) -> ASRService:
    engine = ASREngineFactory.create_engine(engine_name, config)
    return ASRService(engine)


def demonstrate_constraint_1():
    print("\n" + "=" * 60)
    print("约束1：仅通过抽象接口交互")
    print("=" * 60)
    
    print("\n应用层只使用 ASREngine 抽象基类，不直接调用具体引擎的专有API")
    print("接口方法命名与引擎无关：")
    print("  - transcribe()")
    print("  - start_streaming()")
    print("  - send_audio_chunk()")
    print("  - receive_result()")
    print("  - stop_streaming()")
    
    print("\n示例代码：")
    print("  def process_audio(engine: ASREngine, audio: str) -> str:")
    print("      result = engine.transcribe(audio)  # 统一接口")
    print("      return result.text")


def demonstrate_constraint_2():
    print("\n" + "=" * 60)
    print("约束2：引擎实例由外部注入")
    print("=" * 60)
    
    print("\n应用层不自行实例化具体引擎类，而是通过依赖注入方式传入")
    
    print("\n错误做法（禁止）：")
    print("  class BadService:")
    print("      def __init__(self):")
    print("          self.engine = WeNetAdapter()  # 直接实例化，禁止！")
    
    print("\n正确做法（依赖注入）：")
    print("  class GoodService:")
    print("      def __init__(self, engine: ASREngine):  # 通过参数注入")
    print("          self.engine = engine")
    
    print("\n使用示例：")
    print("  engine = ASREngineFactory.create_engine('wenet', {'device': 'cpu'})")
    print("  service = ASRService(engine)  # 注入引擎实例")


def demonstrate_constraint_3():
    print("\n" + "=" * 60)
    print("约束3：配置与代码分离")
    print("=" * 60)
    
    print("\n引擎切换通过配置文件实现，无需修改代码")
    
    print("\n配置文件示例 (config_wenet.yaml):")
    print("  asr:")
    print("    engine: wenet")
    print("    wenet:")
    print("      device: cpu")
    print("      model_name: wenetspeech")
    
    print("\n配置文件示例 (config_funasr.yaml):")
    print("  asr:")
    print("    engine: funasr")
    print("    funasr:")
    print("      device: cpu")
    print("      model_name: funasr-paraformer")
    
    print("\n代码无需修改，只需改变配置：")
    print("  service = create_service_from_config('config.yaml')")
    print("  # 切换引擎只需修改 config.yaml 中的 asr.engine")
    
    print("\n新增引擎只需：")
    print("  1. 创建新的适配器类（如 FunASRAdapter）")
    print("  2. 使用 @register_engine 装饰器注册")
    print("  3. 在配置文件中添加相应配置")
    print("  （应用层代码无需任何改动）")


def demonstrate_constraint_4():
    print("\n" + "=" * 60)
    print("约束4：适配器负责格式转换")
    print("=" * 60)
    
    print("\n应用层只使用标准格式：16kHz 单声道 PCM 字节流")
    print("适配器负责将标准格式转换为目标引擎所需的格式")
    
    print("\n标准音频配置 (所有引擎统一):")
    standard_config = AudioConfig(
        sample_rate=16000,
        channels=1,
        sample_width=2,
        format="pcm",
        encoding="s16le",
    )
    print(f"  {standard_config.to_dict()}")
    
    print("\n适配器内部处理：")
    print("  - WeNetAdapter: 直接使用 16kHz PCM（原生支持）")
    print("  - FunASRAdapter: 可能需要转换采样率/编码格式")
    print("  - WhisperAdapter: 可能需要转换为 mel-spectrogram")
    
    print("\n应用层无需知道引擎对音频格式的特殊要求")
    print("只需按标准格式发送音频数据即可")


def demonstrate_constraint_5():
    print("\n" + "=" * 60)
    print("约束5：返回值格式标准化")
    print("=" * 60)
    
    print("\n所有引擎适配器的返回值都是统一的 ASRResult 格式")
    
    print("\nASRResult 结构：")
    print("  - text: 识别文本（主字段）")
    print("  - is_final: 是否为最终结果")
    print("  - segments: 分段信息列表")
    print("  - tokens: 词/字级别的详细信息")
    print("  - confidence: 置信度")
    print("  - language: 语言")
    print("  - metadata: 扩展元数据")
    
    print("\nSegment 结构：")
    print("  - text: 分段文本")
    print("  - start_time: 开始时间（秒）")
    print("  - end_time: 结束时间（秒）")
    print("  - tokens: 词/字级别信息")
    print("  - confidence: 置信度")
    
    print("\nTokenInfo 结构：")
    print("  - token: 词/字")
    print("  - start_time: 开始时间")
    print("  - end_time: 结束时间")
    print("  - confidence: 置信度")
    
    print("\n应用层统一处理示例：")
    print("  result = engine.transcribe(audio)")
    print("  print(f'识别结果: {result.text}')")
    print("  print(f'置信度: {result.confidence}')")
    print("  print(f'是否最终: {result.is_final}')")
    print("  ")
    print("  # 统一格式输出")
    print("  output = result.to_dict()")


def demonstrate_constraint_6():
    print("\n" + "=" * 60)
    print("约束6：禁止在应用层编写引擎专属异常处理")
    print("=" * 60)
    
    print("\n应用层只捕获抽象接口定义的通用异常")
    print("适配器负责将引擎特定异常包装为通用异常")
    
    print("\n通用异常类：")
    print("  - ASRException: 基类异常")
    print("  - ConnectionError: 连接错误")
    print("  - RecognitionTimeout: 识别超时")
    print("  - ModelLoadError: 模型加载错误")
    print("  - AudioFormatError: 音频格式错误")
    
    print("\n错误做法（禁止）：")
    print("  try:")
    print("      result = wenet_engine.transcribe(audio)")
    print("  except WeNetSpecificError as e:  # 引擎专属异常，禁止！")
    print("      handle_wenet_error(e)")
    print("  except FunASRSpecificError as e:  # 引擎专属异常，禁止！")
    print("      handle_funasr_error(e)")
    
    print("\n正确做法：")
    print("  try:")
    print("      result = engine.transcribe(audio)")
    print("  except ModelLoadError as e:")
    print("      print(f'模型加载失败: {e}')")
    print("  except AudioFormatError as e:")
    print("      print(f'音频格式错误: {e}')")
    print("  except RecognitionTimeout as e:")
    print("      print(f'识别超时: {e}')")
    print("  except ASRException as e:")
    print("      print(f'ASR错误: {e}')")
    
    print("\n适配器内部处理示例：")
    print("  class WeNetAdapter(ASREngine):")
    print("      def transcribe(self, audio, ...):")
    print("          try:")
    print("              return self._model.transcribe(audio)")
    print("          except WeNetModelNotFoundError as e:")
    print("              raise ModelLoadError(f'Model not found: {e}') from e")
    print("          except WeNetAudioError as e:")
    print("              raise AudioFormatError(f'Invalid audio: {e}') from e")


def main():
    print("=" * 60)
    print("多ASR引擎切换架构 - 六大约束演示")
    print("=" * 60)
    
    demonstrate_constraint_1()
    demonstrate_constraint_2()
    demonstrate_constraint_3()
    demonstrate_constraint_4()
    demonstrate_constraint_5()
    demonstrate_constraint_6()
    
    print("\n" + "=" * 60)
    print("演示完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
