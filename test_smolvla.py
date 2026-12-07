import torch

try:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    HAS_PROCESSOR = True
except ImportError:
    from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    HAS_PROCESSOR = False

device = "cuda" if torch.cuda.is_available() else "cpu"
print("当前运行设备:", device)

model_id = "lerobot/smolvla_base"
policy = SmolVLAPolicy.from_pretrained(model_id).to(device)
policy.eval()
print(f"1/2 模型权重加载成功！总参数量: {sum(p.numel() for p in policy.parameters()) / 1e6:.1f}M")

obs = {"task": "pick up the cube"}
for key, feat in policy.config.input_features.items():
    obs[key] = torch.rand(1, *feat.shape, device=device)

if HAS_PROCESSOR:
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=model_id)
    batch = preprocessor(obs)
else:
    obs["task"] = [obs["task"]]
    batch = obs

with torch.inference_mode():
    action = policy.select_action(batch)
    if HAS_PROCESSOR:
        action = postprocessor(action)

print("2/2 前向推理成功！输出动作张量形状:", tuple(action.shape))