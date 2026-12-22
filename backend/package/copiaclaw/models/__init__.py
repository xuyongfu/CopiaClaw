"""模型子包的惰性导出入口，延迟加载聊天与向量模型实现。"""

__all__ = ["select_model", "select_embedding_model", "get_embedding_model_info_by_id"]


def __getattr__(name: str):
    """按需导入并返回 __all__ 中声明的模型选择接口。

    导入延迟到首次属性访问，避免包初始化时加载 langchain 等重依赖；
    未声明的属性抛 AttributeError。
    """
    if name == "select_model":
        from copiaclaw.models.chat import select_model

        return select_model

    if name in {"select_embedding_model", "get_embedding_model_info_by_id"}:
        from copiaclaw.models.embed import get_embedding_model_info_by_id, select_embedding_model

        return {
            "select_embedding_model": select_embedding_model,
            "get_embedding_model_info_by_id": get_embedding_model_info_by_id,
        }[name]

    raise AttributeError(f"module 'copiaclaw.models' has no attribute {name!r}")


def __dir__():
    """返回包含惰性导出名的模块属性列表。"""
    return sorted(set(globals()) | set(__all__))
