"""线程安全的进程内单例元类。"""

from threading import Lock


class SingletonMeta(type):
    """按类缓存唯一实例，并用共享锁保护首次构造。"""

    _instances = {}
    _lock: Lock = Lock()

    def __call__(cls, *args, **kwargs):
        """返回缓存实例；不存在时在锁内构造并缓存。"""
        with cls._lock:
            if cls not in cls._instances:
                cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]
