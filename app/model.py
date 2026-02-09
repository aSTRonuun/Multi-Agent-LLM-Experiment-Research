from langchain_community.chat_models import ChatOllama

from app.config import ModelConfig


def build_llm(config: ModelConfig) -> ChatOllama:
    kwargs: dict[str, object] = {}
    if config.num_ctx is not None:
        kwargs["num_ctx"] = config.num_ctx
    return ChatOllama(
        model=config.name,
        temperature=config.temperature,
        **kwargs,
    )
