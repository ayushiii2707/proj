import sys, json
from safetensors.torch import load_file
a, b = load_file(sys.argv[1]), load_file(sys.argv[2])
changed = {k for k in a if k in b and not (a[k].float() - b[k].float()).abs().max() == 0}
groups = {}
for k in a:
    g = "vlm_vision" if "vision_model" in k else "vlm_text" if ("text_model" in k or "lm_head" in k) else "expert_or_proj"
    groups.setdefault(g, [0, 0]); groups[g][1] += 1; groups[g][0] += k in changed
print(json.dumps({g: f"{c}/{n} tensors changed" for g, (c, n) in groups.items()}, indent=1))
