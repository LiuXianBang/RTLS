"""
配置文件管理工具类
支持JSON格式的配置文件读写和缓存管理
"""

import json
import os
from typing import Any, Optional, Dict
from pathlib import Path


class ConfigManager:
    """配置文件管理器

    功能:
    - 基于JSON格式的配置文件
    - 支持读写配置
    - 提供缓存机制快速访问
    - 支持嵌套键访问 (例如: "database.host")
    """

    def __init__(self, config_file: str = "config.json", auto_create: bool = True):
        """初始化配置管理器

        Args:
            config_file: 配置文件路径
            auto_create: 如果配置文件不存在是否自动创建
        """
        self.config_file = Path(config_file)
        self._cache: Dict[str, Any] = {}
        self._loaded = False

        if auto_create and not self.config_file.exists():
            self._create_default_config()

        self.load()

    def _create_default_config(self):
        """创建默认配置文件"""
        default_config = {}
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(default_config, f, indent=4, ensure_ascii=False)

    def load(self) -> Dict[str, Any]:
        """从文件加载配置到缓存

        Returns:
            配置字典
        """
        if not self.config_file.exists():
            raise FileNotFoundError(f"配置文件不存在: {self.config_file}")

        with open(self.config_file, 'r', encoding='utf-8') as f:
            self._cache = json.load(f)

        self._loaded = True
        return self._cache

    def save(self) -> None:
        """将缓存中的配置保存到文件"""
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(self._cache, f, indent=4, ensure_ascii=False)

    def reload(self) -> Dict[str, Any]:
        """重新加载配置文件

        Returns:
            配置字典
        """
        return self.load()

    def get(self, key: str, default: Any = None) -> Any:
        """从缓存获取配置值

        支持嵌套键访问，使用点号分隔，例如: "database.host"

        Args:
            key: 配置键，支持嵌套访问
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split('.')
        value = self._cache

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any, auto_save: bool = True) -> None:
        """设置配置值到缓存

        支持嵌套键设置，使用点号分隔，例如: "database.host"

        Args:
            key: 配置键，支持嵌套访问
            value: 配置值
            auto_save: 是否自动保存到文件
        """
        keys = key.split('.')
        current = self._cache

        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]

        current[keys[-1]] = value

        if auto_save:
            self.save()

    def delete(self, key: str, auto_save: bool = True) -> bool:
        """删除配置项

        Args:
            key: 配置键，支持嵌套访问
            auto_save: 是否自动保存到文件

        Returns:
            是否删除成功
        """
        keys = key.split('.')
        current = self._cache

        for k in keys[:-1]:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return False

        if isinstance(current, dict) and keys[-1] in current:
            del current[keys[-1]]
            if auto_save:
                self.save()
            return True

        return False

    def has(self, key: str) -> bool:
        """检查配置项是否存在

        Args:
            key: 配置键，支持嵌套访问

        Returns:
            是否存在
        """
        keys = key.split('.')
        current = self._cache

        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return False

        return True

    def get_all(self) -> Dict[str, Any]:
        """获取所有配置

        Returns:
            完整的配置字典
        """
        return self._cache.copy()

    def update(self, config_dict: Dict[str, Any], auto_save: bool = True) -> None:
        """批量更新配置

        Args:
            config_dict: 配置字典
            auto_save: 是否自动保存到文件
        """
        self._cache.update(config_dict)
        if auto_save:
            self.save()

    def clear(self, auto_save: bool = True) -> None:
        """清空所有配置

        Args:
            auto_save: 是否自动保存到文件
        """
        self._cache.clear()
        if auto_save:
            self.save()

    def __getitem__(self, key: str) -> Any:
        """支持字典式访问: config['key']"""
        return self.get(key)

    def __setitem__(self, key: str, value: Any) -> None:
        """支持字典式设置: config['key'] = value"""
        self.set(key, value)

    def __contains__(self, key: str) -> bool:
        """支持 in 操作符: 'key' in config"""
        return self.has(key)

    def __repr__(self) -> str:
        """字符串表示"""
        return f"ConfigManager(file='{self.config_file}', loaded={self._loaded})"
