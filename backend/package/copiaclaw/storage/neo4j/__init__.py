"""Neo4j 存储包：导出连接管理器、读写查询辅助与共享连接入口。"""

from .manager import (
    Neo4jConnectionManager,
    close_shared_neo4j_connection,
    get_shared_neo4j_connection,
    neo4j_read,
    neo4j_write,
    safe_neo4j_label,
)

__all__ = [
    "Neo4jConnectionManager",
    "close_shared_neo4j_connection",
    "get_shared_neo4j_connection",
    "neo4j_read",
    "neo4j_write",
    "safe_neo4j_label",
]
