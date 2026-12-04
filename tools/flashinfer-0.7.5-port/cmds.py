import json
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module
spec = gen_cutlass_fused_moe_sm120_module(False)
cmds = spec.get_compile_commands()
out = [c for c in cmds if c["file"].endswith(("flashinfer_cutlass_fused_moe_binding.cu","cutlass_fused_moe_instantiation.cu"))]
json.dump(out, open("/ws/cmds.json","w"), indent=1)
print(spec.name, len(cmds))
