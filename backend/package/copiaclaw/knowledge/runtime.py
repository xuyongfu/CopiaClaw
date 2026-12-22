"""知识库运行时单例。"""

import os

from copiaclaw.config import get_runtime_dir
from copiaclaw.knowledge.factory import KnowledgeBaseFactory
from copiaclaw.knowledge.implementations.dify import DifyKB
from copiaclaw.knowledge.implementations.milvus import MilvusKB
from copiaclaw.knowledge.implementations.notion import NotionKB
from copiaclaw.knowledge.manager import KnowledgeBaseManager

KnowledgeBaseFactory.register(MilvusKB)
KnowledgeBaseFactory.register(DifyKB)
KnowledgeBaseFactory.register(NotionKB)

knowledge_base = KnowledgeBaseManager(os.path.join(get_runtime_dir(), "knowledge_base_data"))
