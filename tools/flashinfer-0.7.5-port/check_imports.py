import importlib, json, sys, warnings

warnings.filterwarnings("ignore")
items = json.load(open("/port/imports.json"))
bad = []
for mod, name, files in items:
    try:
        m = importlib.import_module(mod)
        if name is not None and not hasattr(m, name):
            try:
                importlib.import_module(mod + "." + name)
            except Exception as e:
                bad.append(
                    (
                        mod,
                        name,
                        files[:2],
                        f"missing attr ({type(e).__name__}: {e})"[:200],
                    )
                )
    except Exception as e:
        bad.append((mod, name, files[:2], f"{type(e).__name__}: {e}"[:200]))
for b in bad:
    print("FAIL", b)
print("checked", len(items), "failed", len(bad))
sys.exit(bool(bad))
