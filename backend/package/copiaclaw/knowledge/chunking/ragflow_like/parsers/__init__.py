"""内置 Markdown 分块解析器集合：通用、问答、书籍、法规与严格分隔。"""

from copiaclaw.knowledge.chunking.ragflow_like.parsers import book, general, laws, qa, separator

__all__ = ["general", "qa", "book", "laws", "separator"]
