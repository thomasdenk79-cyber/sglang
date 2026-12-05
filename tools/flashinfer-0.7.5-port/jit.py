import sys

src, dst, variant = sys.argv[1:]
if variant not in ("vt", "vtoea"):
    raise ValueError(f"unknown variant: {variant}")
source = open(src).read()
old = 'module_name or f"fused_moe_{device_arch}"'
new = f'module_name or f"fused_moe_{{device_arch}}_u2_{variant}"'
if source.count(old) != 1:
    raise ValueError("stock fused_moe module-name site changed")
open(dst, "w").write(source.replace(old, new))
