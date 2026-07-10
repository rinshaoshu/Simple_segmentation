"""
models 包 - 自动扫描注册 + build_model 入口

约定:
  每个模型文件定义一个模型类，通过 __model_name__ 属性声明名称。
  __init__.py 会自动扫描 models/ 下所有 .py 文件，发现并注册。

用法:
    from models import build_model, list_models
    model = build_model(cfg)
    names = list_models()
"""

import importlib
import os
from pathlib import Path
from typing import List


# 手动导入已知模型
from .unet import UNet
from .deeplabv3plus import DeepLabV3Plus
from .cmx import CMX
from .sa_gate import SA_Gate


_MODEL_REGISTRY: dict = {}


def _auto_register():
    """扫描 models/ 目录下所有 .py 文件，自动注册模型"""
    if _MODEL_REGISTRY:
        return  # 已经注册过了

    _dir = Path(__file__).parent
    for f in _dir.glob("*.py"):
        if f.name.startswith("_") or f.name == "registry.py":
            continue
        mod_name = f.stem
        try:
            mod = importlib.import_module(f".{mod_name}", package="models")
        except Exception as e:
            print(f"[models] 跳过 {mod_name}: {e}")
            continue
        # 查找模块中的模型类
        
        for attr_name in dir(mod):
            cls = getattr(mod, attr_name)
            if (isinstance(cls, type) and
                    hasattr(cls, "__model_name__") and
                    cls.__model_name__ not in _MODEL_REGISTRY):
                _MODEL_REGISTRY[cls.__model_name__] = cls
                print(f"[models] 注册: {cls.__model_name__} ← {mod_name}.{attr_name}")


def list_models() -> List[str]:
    """列出所有已注册的模型名称"""
    _auto_register()
    return sorted(_MODEL_REGISTRY.keys())


def build_model(cfg):
    """
    根据 cfg.MODEL_NAME 构建模型实例

    从 cfg.MODEL_PARAMS[cfg.MODEL_NAME] 获取模型专属参数，
    自动传入 num_classes=cfg.NUM_CLASSES, in_channels=cfg.IN_CHANNELS
    """
    _auto_register()
    name = cfg.MODEL_NAME.lower()

    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"未知模型: '{name}'，可用: {list_models()}"
        )

    model_cls = _MODEL_REGISTRY[name]
    params    = cfg.get_model_params()

    return model_cls(
        num_classes = cfg.NUM_CLASSES,
        in_channels = cfg.IN_CHANNELS,
        **params,
    )
