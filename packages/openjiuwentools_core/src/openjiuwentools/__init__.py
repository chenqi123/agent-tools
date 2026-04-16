"""
openjiuwentools - OpenJiuwen Agent Tools

A comprehensive toolkit for building AI agent applications.
"""

__version__ = "0.1.0"
__author__ = "OpenJiuwen Team"

# 命名空间包设置
try:
    import pkgutil

    __path__ = pkgutil.extend_path(__path__, __name__)
except ImportError:
    pass

__all__ = ["__version__", "__author__"]
