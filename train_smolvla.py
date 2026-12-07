r"""lerobot-train 的启动包装器：先打 PyAV 兼容补丁，再给训练循环加"暂停文件"支持。

用法（参数与 lerobot-train 完全一致）：
    python train_smolvla.py --policy.type=smolvla \
        --policy.pretrained_path=<smolvla_base 本地快照目录> \
        --dataset.repo_id=local/so101_pick_cube \
        --dataset.root=D:\smolvla_work\datasets\so101_pick_cube --dataset.video_backend=pyav \
        --output_dir=outputs/smolvla_so101 --steps=6000 --batch_size=16 --num_workers=0 \
        --save_freq=250 --log_freq=50

暂停 / 恢复：
    1) 新建 D:\smolvla_work\logs\PAUSE 文件 -> 下一步更新前挂起（删除后自动继续），
       训练状态、优化器都在内存里，不会丢；
    2) Ctrl+C / 关闭进程 -> 训练结束，但每 --save_freq 步存了
       outputs\...\checkpoints\NNNNNN\，重跑时加 --resume=true 从最新 checkpoint 继续。
       Windows 上 dataloader 用 --num_workers=0，多进程会卡死。
"""

import pathlib
import time

import lerobot_compat  # noqa: F401  （必须在 lerobot 之前）

PAUSE_FILE = pathlib.Path(r"D:\smolvla_work\logs\PAUSE")

import lerobot.scripts.lerobot_train as lt  # noqa: E402

_orig_update_policy = lt.update_policy
_announced = False


def _paused_update_policy(*args, **kwargs):
    global _announced
    if PAUSE_FILE.exists():
        if not _announced:
            print(f"[pause] 检测到 {PAUSE_FILE}，训练挂起中（删除该文件继续）", flush=True)
            _announced = True
        while PAUSE_FILE.exists():
            time.sleep(1.0)
        print("[pause] 继续训练", flush=True)
        _announced = False
    return _orig_update_policy(*args, **kwargs)


# 注意：必须直接调用同模块里的 main()，不能用 runpy 再执行一遍模块——
# runpy 会建一份新的模块命名空间，这里的 monkeypatch 就失效了。
lt.update_policy = _paused_update_policy

if __name__ == "__main__":
    lt.main()
