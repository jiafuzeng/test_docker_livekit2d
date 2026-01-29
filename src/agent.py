# 导入日志模块
import asyncio
import logging

# 导入环境变量加载工具
from dotenv import load_dotenv
# 导入 LiveKit 实时通信模块
from livekit import rtc
# 导入 LiveKit Agents 核心组件
from livekit.agents import (
    Agent,              # 智能体基类
    AgentServer,        # 智能体服务器
    AgentSession,      # 智能体会话
    CloseEvent,        # 会话关闭事件（用于判断是否为 STT 错误触发的重连）
    CloseReason,       # 关闭原因枚举
    JobContext,        # 任务上下文
    JobProcess,        # 任务进程
    cli,               # 命令行接口
    inference,         # 推理模块（STT、LLM、TTS）
    room_io,           # 房间输入输出选项
)
from livekit.agents.voice.agent_session import SessionConnectOptions
# 导入 LiveKit 插件：噪声消除和 Silero VAD
from livekit.plugins import noise_cancellation, silero
# 导入多语言转接检测模型
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins import cartesia
from livekit.plugins import assemblyai
import os

# 创建日志记录器
logger = logging.getLogger("agent")

# 从 .env.local 文件加载环境变量
load_dotenv(".env.local")


class Assistant(Agent):
    """
    语音 AI 助手类，继承自 Agent 基类
    负责处理用户交互并生成响应
    """
    def __init__(self) -> None:
        """
        初始化助手，设置系统指令
        这些指令定义了助手的行为和个性特征
        """
        super().__init__(
            instructions="""You are a helpful voice AI assistant. The user is interacting with you via voice, even if you perceive the conversation as text.
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.""",
        )

    # 要添加工具，请使用 @function_tool 装饰器
    # 下面是一个添加简单天气工具的示例
    # 你还需要在文件顶部添加 `from livekit.agents import function_tool, RunContext`
    # @function_tool
    # async def lookup_weather(self, context: RunContext, location: str):
    #     """使用此工具查找指定位置的当前天气信息
    #
    #     如果天气服务不支持该位置，工具会提示这一点。你必须告诉用户该位置的天气信息不可用。
    #
    #     参数:
    #         location: 要查找天气信息的位置（例如城市名称）
    #     """
    #
    #     logger.info(f"Looking up weather for {location}")
    #
    #     return "sunny with a temperature of 70 degrees."


# 创建智能体服务器实例
server = AgentServer()


def prewarm(proc: JobProcess):
    """
    预热函数：在任务处理前预加载模型
    这样可以减少首次请求的延迟，提升响应速度
    
    参数:
        proc: 任务进程对象，用于存储预加载的模型
    """
    # 预加载 Silero VAD（语音活动检测）模型
    proc.userdata["vad"] = silero.VAD.load()


# 将预热函数设置为服务器的设置函数
server.setup_fnc = prewarm


@server.rtc_session(agent_name="live2d_agent_dev3")
async def my_agent(ctx: JobContext):
    """
    主要的智能体处理函数，处理实时通信会话
    
    参数:
        ctx: 任务上下文，包含房间、进程等信息
    """
    # 日志设置
    # 在此处添加你想要在所有日志条目中包含的其他上下文信息
    ctx.log_context_fields = {
        "room": ctx.room.name,  # 记录房间名称
    }

    # 房间选项与 agent 复用（首次启动与 STT 错误重连时一致）
    room_options = room_io.RoomOptions(
        text_input=True,
        audio_input=room_io.AudioInputOptions(
            noise_cancellation=lambda params: noise_cancellation.BVCTelephony()
            if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
            else noise_cancellation.BVC(),
        ),
        close_on_disconnect=False,
    )
    agent_instance = Assistant()

    # 当前 session 的引用，供参与者和关闭回调使用（重连后会更新）
    current_session: list[AgentSession | None] = [None]
    # STT 错误导致关闭时的重连次数（避免无限重连）
    stt_error_retry_count: list[int] = [0]
    MAX_STT_ERROR_RETRIES = 3

    async def start_session() -> AgentSession:
        """创建并启动一个 AgentSession，配置与首次一致。"""
        s = AgentSession(
            #stt=cartesia.STT(model="ink-whisper",language="en",api_key=os.getenv("CARTESIA_API_KEY")),
            stt=assemblyai.STT(end_of_turn_confidence_threshold=0.4,min_end_of_turn_silence_when_confident=400,max_turn_silence=1280,api_key=os.getenv("ASSEMBLYAI_API_KEY")),
            llm=inference.LLM(model="openai/gpt-4.1-mini"),
            tts=inference.TTS(model="cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
            turn_detection=MultilingualModel(),
            vad=ctx.proc.userdata["vad"],
            preemptive_generation=True,
            conn_options=SessionConnectOptions(max_unrecoverable_errors=6),
        )
        await s.start(agent=agent_instance, room=ctx.room, room_options=room_options)
        return s

    # 参与者重新进入房间时重新绑定到当前 session
    def on_participant_connected(participant: rtc.RemoteParticipant) -> None:
        s = current_session[0]
        if s is None:
            return
        try:
            rio = s.room_io
            if rio.linked_participant is None:
                rio.set_participant(participant.identity)
                logger.info(
                    "Re-bound session to participant after rejoin",
                    extra={"room": ctx.room.name, "identity": participant.identity},
                )
        except RuntimeError:
            logger.error("Failed to re-bind session to participant after rejoin")

    def on_participant_disconnected(
        participant: rtc.RemoteParticipant,
        *_args: object,
        **_kwargs: object,
    ) -> None:
        reason = getattr(participant, "disconnect_reason", None)
        reason_name = (
            rtc.DisconnectReason.Name(reason) if reason is not None else "unknown"
        )
        logger.info(
            "Participant left room",
            extra={
                "room": ctx.room.name,
                "identity": participant.identity,
                "disconnect_reason": reason_name,
            },
        )

    def on_user_transcribed(ev: object) -> None:
        if hasattr(ev, "transcript"):
            logger.debug(
                "User speech transcribed",
                extra={"room": ctx.room.name, "transcript": getattr(ev, "transcript", "")},
            )

    async def restart_session_after_stt_error() -> None:
        """STT 错误导致关闭后，重新创建并启动 session，并重新注册该 session 的回调。"""
        try:
            new_session = await start_session()
            current_session[0] = new_session
            new_session.on("close", on_session_close)
            new_session.on("user_input_transcribed", on_user_transcribed)
            logger.info(
                "Session restarted after STT error",
                extra={
                    "room": ctx.room.name,
                    "attempt": stt_error_retry_count[0],
                },
            )
        except Exception as e:
            logger.exception("Failed to restart session after STT error: %s", e)

    def on_session_close(ev: object) -> None:
        # 仅对「因 STT 错误关闭」做有限次重连
        if isinstance(ev, CloseEvent) and ev.reason == CloseReason.ERROR and ev.error is not None:
            if getattr(ev.error, "type", None) == "stt_error":
                if stt_error_retry_count[0] < MAX_STT_ERROR_RETRIES:
                    stt_error_retry_count[0] += 1
                    asyncio.create_task(restart_session_after_stt_error())
                    return
                logger.error(
                    "Max STT error retries reached, not restarting session",
                    extra={"room": ctx.room.name},
                )
        # 非 STT 错误或超过重试次数：清理回调，不再重连
        ctx.room.off("participant_connected", on_participant_connected)
        ctx.room.off("participant_disconnected", on_participant_disconnected)
        s = current_session[0]
        if s is not None:
            s.off("user_input_transcribed", on_user_transcribed)
            s.off("close", on_session_close)

    # 首次启动
    session = await start_session()
    current_session[0] = session

    # 房间事件：参与者进入时重绑定 session，离开时打日志
    ctx.room.on("participant_connected", on_participant_connected)
    # 参与者离开房间时记录 disconnect_reason 等监控日志
    ctx.room.on("participant_disconnected", on_participant_disconnected)
    # 会话事件：close 用于 STT 错误重连与清理
    session.on("close", on_session_close)
    # 用户语音转写结果（DEBUG 级别），用于排查 STT 是否识别到语音
    session.on("user_input_transcribed", on_user_transcribed)

    await ctx.connect()


# 主程序入口
if __name__ == "__main__":
    # 运行智能体服务器应用
    cli.run_app(server)
