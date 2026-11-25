# R01 combined stack assembly

- Base pin: 0fde0356cc44bca9a7727a3a2e2c2d10cd5bd30f
- Groups: gdense gkv gmoe
- Patches: /tmp/opencode/r01-patches/*.patch
- Assembly mode: --apply (gate R01_ASSEMBLE_OK=1)
- FI Cake payload: prepared separately under /tmp/opencode/r01-fi/ (not applied here)
- PORT_NOTES.md excluded per group; see /tmp/opencode/r01-{gdense,gkv,gmoe}/PORT_NOTES.md
- Status: PREPARED, not GPU-screened, not qualified. No gpu_validated claim.
- Next: CPU diff review of duplicate symbols, ABI/venv isolation check, then
  owner-authorized GPU correctness/KV parity before any ABBA or promotion.
