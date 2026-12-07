"""lerobot 0.7.0 + PyAV 19 的兼容补丁。

lerobot 0.7.0 声明依赖 av>=15,<16，但本机装的是 PyAV 19（升级其它包时带上的）。
PyAV 19 删掉了 lerobot 用到的两个接口：

1. ``av.option`` 子模块（只用于类型注解，但注解在 def 时求值，导入即崩）；
2. ``Codec.descriptor.options``（lerobot 用它做编码参数校验）。

补丁做法：
- 先挂一个占位 ``av.option``；
- 再把 ``lerobot.datasets.pyav_utils._get_codec_options_by_name`` 换成一个
  宽松的桩，返回一组"什么值都接受"的 option 描述。

真正的编码走 ``av.open`` / ``stream.encode``，PyAV 15→19 没变，因此不影响写视频。
若以后把 av 降到 15.x，本模块自动什么都不做。

用法：任何 ``from lerobot...`` 之前先 ``import lerobot_compat``。
"""

from __future__ import annotations

import sys
import types

import av


def ensure_av_option() -> None:
    if hasattr(av, "option"):
        return
    mod = types.ModuleType("av.option")

    class Option:  # 占位类型，仅用于注解
        pass

    mod.Option = Option  # type: ignore[attr-defined]
    sys.modules["av.option"] = mod
    av.option = mod  # type: ignore[attr-defined]


class _OptionType:
    def __init__(self, name: str) -> None:
        self.name = name


class _Option:
    """模拟 PyAV ``Option``：type/min/max/choices 都取宽松值。"""

    def __init__(self, name: str, type_name: str) -> None:
        self.name = name
        self.type = _OptionType(type_name)
        self.min = 0.0
        self.max = 1e9
        self.choices = None


_STRING_OPTS = {
    "preset", "tune", "svtav1-params", "profile", "level", "x265-params",
    "movflags", "flags", "partitions",
}
_NUMERIC_OPTS = {
    "crf", "threads", "row-mt", "q:v", "rc", "qp", "global_quality", "bitrate",
    "maxrate", "bufsize", "gop", "pix_fmt",
}


def _patched_options(vcodec: str) -> dict[str, _Option]:
    opts: dict[str, _Option] = {}
    for k in _STRING_OPTS:
        opts[k] = _Option(k, "STRING")
    for k in _NUMERIC_OPTS:
        opts[k] = _Option(k, "INT64")
    return opts


def patch_lerobot_pyav() -> None:
    try:
        import lerobot.datasets.pyav_utils as pu
    except Exception:
        return
    if getattr(pu, "_av19_compat", False):
        return
    pu._get_codec_options_by_name = _patched_options  # type: ignore[attr-defined]
    pu._av19_compat = True  # type: ignore[attr-defined]


ensure_av_option()
patch_lerobot_pyav()

# 编码时 libsvtav1 会在 stderr 刷几百行配置日志，压到只报错
try:
    av.logging.set_level(av.logging.ERROR)
except Exception:
    pass
