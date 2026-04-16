"""测试配置"""

import asyncio
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def event_loop():
    """创建事件循环"""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_worker_config_json(tmp_path: Path) -> Path:
    """创建示例JSON配置文件"""
    config_file = tmp_path / "workers.json"
    config_file.write_text(
        """{
  "workers": [
    {
      "worker_id": "test-worker-1",
      "model": "test-model",
      "url": "http://localhost:8001/v1",
      "available_memory": 1000000,
      "current_load": 10,
      "cached_prefixes": ["prefix-1", "prefix-2"]
    },
    {
      "worker_id": "test-worker-2",
      "model": "test-model",
      "url": "http://localhost:8002/v1",
      "available_memory": 800000,
      "current_load": 5,
      "cached_prefixes": ["prefix-2", "prefix-3"]
    }
  ]
}"""
    )
    return config_file


@pytest.fixture
def sample_worker_config_yaml(tmp_path: Path) -> Path:
    """创建示例YAML配置文件"""
    config_file = tmp_path / "workers.yaml"
    config_file.write_text(
        """workers:
  - worker_id: test-worker-1
    model: test-model
    url: http://localhost:8001/v1
    available_memory: 1000000
    current_load: 10
    cached_prefixes:
      - prefix-1
      - prefix-2

  - worker_id: test-worker-2
    model: test-model
    url: http://localhost:8002/v1
    available_memory: 800000
    current_load: 5
    cached_prefixes:
      - prefix-2
      - prefix-3
"""
    )
    return config_file


@pytest.fixture
def invalid_worker_config(tmp_path: Path) -> Path:
    """创建无效的配置文件"""
    config_file = tmp_path / "invalid_workers.json"
    config_file.write_text(
        """{
  "workers": [
    {
      "worker_id": "test-worker-1",
      "model": "test-model"
    }
  ]
}"""
    )
    return config_file
