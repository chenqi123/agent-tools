"""测试配置"""

import asyncio
import sys
from pathlib import Path

import pytest

# 将 site-packages 路径移到最前面，确保能正确导入第三方库
_site_packages = [p for p in sys.path if "site-packages" in p and "openjiuwentools" not in p]
for p in reversed(_site_packages):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)


@pytest.fixture(scope="session")
def event_loop():
    """创建事件循环"""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_worker_config_json(tmp_path: Path) -> Path:
    """创建示例JSON配置文件"""
    return tmp_path / "workers.json"
