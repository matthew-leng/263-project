def GPT4oModel(*args, **kwargs):
    from .gpt4o import GPT4oModel as _M
    return _M(*args, **kwargs)


def Qwen2VLModel(*args, **kwargs):
    from .qwen2vl import Qwen2VLModel as _M
    return _M(*args, **kwargs)


def Qwen3VLModel(*args, **kwargs):
    from .qwen3vl import Qwen3VLModel as _M
    return _M(*args, **kwargs)


__all__ = ["GPT4oModel", "Qwen2VLModel", "Qwen3VLModel"]
