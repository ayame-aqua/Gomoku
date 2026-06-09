"""
模型版本管理：轮转保存，仅保留最近 N 个 checkpoint。
"""
import os
import glob
import time

MODEL_DIR = 'models'
KEEP_COUNT = 5
BG_SAVE_INTERVAL = 20


def list_models():
    """按修改时间从新到旧列出所有模型"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    files = glob.glob(os.path.join(MODEL_DIR, '*.pth'))
    return sorted(files, key=os.path.getmtime, reverse=True)


def get_latest_model():
    """返回最新模型路径，无则 None"""
    models = list_models()
    return models[0] if models else None


def prune_old_models(keep=KEEP_COUNT):
    """删除超出保留数量的旧模型"""
    for path in list_models()[keep:]:
        try:
            os.remove(path)
        except OSError:
            pass


def save_rotating(policy_value_net, tag='model', keep=KEEP_COUNT, verbose=True):
    """保存模型并轮转，仅保留最近 keep 个"""
    os.makedirs(MODEL_DIR, exist_ok=True)
    ts = time.strftime('%Y%m%d_%H%M%S')
    ms = int(time.time() * 1000) % 1000
    filename = f'{tag}_{ts}_{ms:03d}.pth'
    filepath = os.path.join(MODEL_DIR, filename)
    policy_value_net.save_model(filepath, verbose=verbose)
    prune_old_models(keep)
    remaining = list_models()
    if verbose:
        print(f"  当前保留 {len(remaining)} 个模型 (最多 {keep} 个)")
    return filepath
