import ast, os, sys, json
root = "/srv/community-repos/speedy-wt/U1/python/sglang"
pref = ("flashinfer.fused_moe", "flashinfer.gdn_kernels", "flashinfer._pinned_workspace", "flashinfer.jit")
found = {}
for dp, dn, fn in os.walk(root):
    for f in fn:
        if not f.endswith(".py"): continue
        p = os.path.join(dp, f)
        try: tree = ast.parse(open(p, encoding="utf-8").read())
        except Exception: continue
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 and n.module.startswith(pref):
                for a in n.names:
                    found.setdefault((n.module, a.name), set()).add(os.path.relpath(p, root))
            elif isinstance(n, ast.ImportFrom) and n.module == "flashinfer" and n.level == 0:
                for a in n.names:
                    if ("flashinfer." + a.name).startswith(pref):
                        found.setdefault(("flashinfer", a.name), set()).add(os.path.relpath(p, root))
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.startswith(pref):
                        found.setdefault((a.name, None), set()).add(os.path.relpath(p, root))
json.dump([[m, n, sorted(v)] for (m, n), v in sorted(found.items(), key=lambda x: (x[0][0], x[0][1] or ""))], open("/tmp/opencode/fi/port/imports.json", "w"), indent=0)
print(len(found))
