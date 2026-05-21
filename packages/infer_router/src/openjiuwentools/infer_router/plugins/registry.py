"""插件注册和加载机制"""

import importlib
from collections.abc import Callable
from typing import Any

from loguru import logger

from openjiuwentools.infer_router.plugins.base import PluginBase


class PluginRegistry:
    """插件注册表"""

    def __init__(self):
        self._plugins: dict[str, type[PluginBase]] = {}
        self._instances: dict[str, PluginBase] = {}
        self._loaded_modules: set = set()

    def register(self, plugin_type: str, plugin_class: type[PluginBase]) -> None:
        """
        注册插件类

        Args:
            plugin_type: 插件类型标识
            plugin_class: 插件类
        """
        if plugin_type in self._plugins:
            logger.warning(f"Plugin type '{plugin_type}' already registered, overwriting")
        self._plugins[plugin_type] = plugin_class
        logger.info(f"Registered plugin type: {plugin_type}")

    def unregister(self, plugin_type: str) -> None:
        """
        注销插件类

        Args:
            plugin_type: 插件类型标识
        """
        if plugin_type in self._plugins:
            del self._plugins[plugin_type]
            logger.info(f"Unregistered plugin type: {plugin_type}")

    def create_instance(
        self, plugin_type: str, name: str, config: dict[str, Any] | None = None
    ) -> PluginBase:
        """
        创建插件实例

        Args:
            plugin_type: 插件类型标识
            name: 插件实例名称
            config: 插件配置

        Returns:
            插件实例
        """
        if plugin_type not in self._plugins:
            # 尝试动态加载模块
            self._try_load_module(plugin_type)

        if plugin_type not in self._plugins:
            raise ValueError(f"Unknown plugin type: {plugin_type}")

        plugin_class = self._plugins[plugin_type]
        instance = plugin_class(name, config)
        instance.initialize()

        self._instances[name] = instance
        logger.info(f"Created plugin instance: {name} (type: {plugin_type})")
        return instance

    def _try_load_module(self, plugin_type: str) -> None:
        """
        尝试动态加载插件模块

        Args:
            plugin_type: 插件类型标识
        """
        # 尝试从内置 scorer 模块加载
        try:
            module = importlib.import_module("openjiuwentools.infer_router.plugins.scorers")
            if hasattr(module, "register_plugins"):
                module.register_plugins(self)
                logger.info("Auto-loaded scorers module")
        except ImportError as e:
            logger.debug(f"Failed to auto-load scorers module: {e}")

    def get_instance(self, name: str) -> PluginBase | None:
        """
        获取插件实例

        Args:
            name: 插件实例名称

        Returns:
            插件实例，如果不存在返回 None
        """
        return self._instances.get(name)

    def remove_instance(self, name: str) -> None:
        """
        移除插件实例

        Args:
            name: 插件实例名称
        """
        if name in self._instances:
            self._instances[name].shutdown()
            del self._instances[name]
            logger.info(f"Removed plugin instance: {name}")

    def load_from_module(self, module_path: str) -> None:
        """
        从模块加载插件

        Args:
            module_path: 模块路径，如 'my_module.plugins'
        """
        if module_path in self._loaded_modules:
            logger.debug(f"Module {module_path} already loaded")
            return

        try:
            module = importlib.import_module(module_path)
            if hasattr(module, "register_plugins"):
                module.register_plugins(self)
            self._loaded_modules.add(module_path)
            logger.info(f"Loaded plugins from module: {module_path}")
        except ImportError as e:
            logger.error(f"Failed to load module {module_path}: {e}")

    def load_plugins_from_config(self, config: dict[str, Any]) -> None:
        """
        从配置加载插件

        Args:
            config: 插件配置字典
        """
        # 加载自定义模块
        modules = config.get("modules", [])
        for module_path in modules:
            self.load_from_module(module_path)

        logger.info(f"Loaded {len(modules)} custom plugin modules")

    def shutdown_all(self) -> None:
        """关闭所有插件实例"""
        for name, instance in list(self._instances.items()):
            instance.shutdown()
            del self._instances[name]
        logger.info("All plugin instances have been shutdown")

    def list_registered_types(self) -> list[str]:
        """列出所有已注册的插件类型"""
        return list(self._plugins.keys())


# 全局插件注册表
_global_registry = PluginRegistry()


def register_plugin(plugin_type: str) -> Callable[[type[PluginBase]], type[PluginBase]]:
    """
    装饰器：注册插件类

    Args:
        plugin_type: 插件类型标识

    Returns:
        装饰器函数
    """

    def decorator(cls: type[PluginBase]) -> type[PluginBase]:
        _global_registry.register(plugin_type, cls)
        return cls

    return decorator


def get_registry() -> PluginRegistry:
    """
    获取全局插件注册表

    Returns:
        全局插件注册表实例
    """
    return _global_registry


# 预注册内置的 scorer 插件
def _register_builtin_plugins():
    """注册内置插件"""
    try:
        from openjiuwentools.infer_router.plugins.scorers.kv_cache_utilization import (
            KVCacheUtilizationScorer,
        )
        from openjiuwentools.infer_router.plugins.scorers.load_aware import LoadAwareScorer
        from openjiuwentools.infer_router.plugins.scorers.queue_depth import QueueDepthScorer
        from openjiuwentools.infer_router.plugins.scorers.queue_depth_cgo import QueueDepthScorerCGO
        from openjiuwentools.infer_router.plugins.scorers.session_affinity import (
            SessionAffinityScorer,
        )

        _global_registry.register("load-aware-scorer", LoadAwareScorer)
        _global_registry.register("kv-cache-utilization-scorer", KVCacheUtilizationScorer)
        _global_registry.register("session-affinity-scorer", SessionAffinityScorer)
        _global_registry.register("queue-depth-scorer", QueueDepthScorer)
        _global_registry.register("queue-depth-scorer-cgo", QueueDepthScorerCGO)

        logger.info("Registered built-in scorer plugins")
    except ImportError as e:
        logger.warning(f"Failed to register built-in plugins: {e}")


# 模块加载时自动注册内置插件
_register_builtin_plugins()
