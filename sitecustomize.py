"""让 gluonts 从本地 tar 包读数据集，绕过 raw.githubusercontent.com。

Python 启动时自动 import sitecustomize（PYTHONPATH 上的目录）。
只替换 URL 常量，不改 gluonts 任何逻辑。
tar 包命名规则：<dataset_key>.tar.gz，放在 ~/datasets_cache/

注意：默认不打印任何东西（打印会污染 $(...) 命令替换）。
需要确认生效时设 TSFLOW_VERBOSE=1。
"""
import os
from pathlib import Path

_VERBOSE = bool(os.environ.get("TSFLOW_VERBOSE"))

try:
    from gluonts.dataset.repository import _gp_copula_2019 as _gp

    _CACHE = Path.home() / "datasets_cache"
    for _key, _info in _gp.datasets_info.items():
        _local = _CACHE / f"{_key}.tar.gz"
        if _local.exists():
            _gp.datasets_info[_key] = _info._replace(url=_local.as_uri())
            if _VERBOSE:
                print(f"[sitecustomize] {_key}: url -> {_local.as_uri()}", flush=True)
except Exception as _e:      # 不要影响任何其他 Python 程序
    if _VERBOSE:
        print(f"[sitecustomize] skipped: {_e!r}", flush=True)
