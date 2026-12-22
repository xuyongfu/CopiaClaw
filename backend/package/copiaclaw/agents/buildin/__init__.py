"""内置 Agent 注册与发现入口。

导入时创建 `AgentManager` 单例，自动扫描 `copiaclaw/agents/buildin/` 下各子包并注册
`BaseAgent` 子类，随后立即实例化所有已注册 Agent；单个子包加载失败只记录警告。
"""

import asyncio
import importlib
import inspect
from pathlib import Path

from copiaclaw.agents.base import BaseAgent
from copiaclaw.utils import logger
from copiaclaw.utils.singleton import SingletonMeta


class AgentManager(metaclass=SingletonMeta):
    """内置 Agent 的单例注册表与实例缓存。

    `_classes` 保存类名到 Agent 类的映射，`_instances` 保存 agent_id 到实例的映射；
    负责发现/注册、按需或强制重建实例以及聚合 Agent 信息。
    """

    def __init__(self):
        """初始化空的类注册表与实例缓存。"""
        self._classes = {}
        self._instances = {}  # 存储已创建的 agent 实例

    def register_agent(self, agent_class):
        """按类名注册 Agent 类，同名注册会覆盖旧类。"""
        self._classes[agent_class.__name__] = agent_class

    def init_all_agents(self):
        """预先为所有已注册 Agent 创建（或复用）实例。"""
        for agent_id in self._classes.keys():
            self.get_agent(agent_id)

    def get_agent(self, agent_id, reload=False, reload_graph=False, **kwargs):
        """获取指定 agent_id 的实例。

        实例缺失或 `reload=True` 时新建并缓存；`reload_graph=True` 时清空实例的 graph
        缓存；未知 agent_id 会触发 KeyError；其余 kwargs 当前忽略。
        """
        # 检查是否已经创建了该 agent 的实例
        if reload or agent_id not in self._instances:
            agent_class = self._classes[agent_id]
            self._instances[agent_id] = agent_class()

        # 如果仅需要重新加载 graph，则清空 graph 缓存
        if reload_graph and agent_id in self._instances:
            self._instances[agent_id].reload_graph()

        return self._instances[agent_id]

    def get_agents(self):
        """返回当前已实例化的 Agent 列表。"""
        return list(self._instances.values())

    async def reload_all(self):
        """强制为所有已注册 Agent 重新创建实例，替换原有实例缓存。

        接口为异步但当前实现没有 await 操作。
        """
        for agent_id in self._classes.keys():
            self.get_agent(agent_id, reload=True)

    async def get_agents_info(self, include_configurable_items: bool = True):
        """并发调用已实例化 Agent 的 `get_info`，按实例顺序返回信息字典列表。"""
        agents = self.get_agents()
        return await asyncio.gather(
            *[a.get_info(include_configurable_items=include_configurable_items) for a in agents]
        )

    def auto_discover_agents(self):
        """自动发现并注册 copiaclaw/agents/buildin/ 下的所有智能体。

        遍历 copiaclaw/agents/buildin/ 目录下的所有子文件夹，如果子文件夹包含 __init__.py，
        则尝试从中导入 BaseAgent 的子类并注册。(使用自动导入的方式，支持私有agent)
        """
        # 获取 agents 目录的路径
        agents_dir = Path(__file__).parent

        # 遍历所有子目录
        for item in agents_dir.iterdir():
            # logger.info(f"尝试导入模块：{item}")
            # 跳过非目录、common 目录、__pycache__ 等
            if not item.is_dir() or item.name.startswith("_"):
                continue

            # 检查是否有 __init__.py 文件
            init_file = item / "__init__.py"
            if not init_file.exists():
                logger.warning(f"{item} 不是一个有效的模块")
                continue

            # 尝试导入模块
            try:
                module_name = f"copiaclaw.agents.buildin.{item.name}"
                module = importlib.import_module(module_name)

                # 查找模块中所有 BaseAgent 的子类
                for name, obj in inspect.getmembers(module):
                    if (
                        inspect.isclass(obj)
                        and issubclass(obj, BaseAgent)
                        and obj is not BaseAgent
                        and obj.__module__.startswith(module_name)
                    ):
                        logger.info(f"自动发现智能体: {obj.__name__} 来自 {item.name}")
                        self.register_agent(obj)

            except Exception as e:
                logger.warning(f"无法从 {item.name} 加载智能体: {e}")


agent_manager = AgentManager()
# 自动发现并注册所有智能体
agent_manager.auto_discover_agents()
agent_manager.init_all_agents()

__all__ = ["agent_manager"]


if __name__ == "__main__":
    pass
