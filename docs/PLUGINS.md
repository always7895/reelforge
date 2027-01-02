# Plugins / 插件

## English

Plugins register entry points alongside ReelForge (`reelforge.backends`, `reelforge.tts`, `reelforge.publishers`, `reelforge.sources`, `reelforge.exporters`). Plugins execute with full user permissions; install only trusted code.

- Entry point names must match `cls.name` (`[A-Za-z0-9_-]+`) and never override built-in names.
- Source plugins cannot clear commercial rights: self-reported `allowed` is downgraded to `unknown`, and `forbidden` is permanent.
- Bridge security rules (mechanically enforced by `reelforge lint-rules --all`):
  1. Invoke external tools with `subprocess.run([...], shell=False)` and explicit `"--"` before file/URL operands.
  2. Reject leading-dash filenames (`startswith("-")`) to prevent option injection.
  3. Never hardcode secrets or personal paths; read credentials from environment variables only.
  4. Keep all deliveries on `HOLD` until human sign-off.
- Safe templates: [flow_bridge_template.py](../examples/plugins/flow_bridge_template.py), [colab_notebook_bridge_template.py](../examples/plugins/colab_notebook_bridge_template.py), [blender_cli_bridge_template.py](../examples/plugins/blender_cli_bridge_template.py), [comfyui_workflow_template.json](../examples/plugins/comfyui_workflow_template.json).

## 繁體中文

插件透過 Python entry points（`reelforge.backends`、`reelforge.tts`、`reelforge.publishers`、`reelforge.sources`、`reelforge.exporters`）向 ReelForge 註冊。插件以使用者完整權限執行，請只安裝可信來源。

- Entry point 名稱須等於類別 `name` 屬性（英數字、`-`、`_`），且不會覆蓋內建項目。
- 來源插件無法替素材放行商業授權：自報 `allowed` 一律記為 `unknown`，`forbidden` 永不解除。
- 橋接安全紅線（由 `reelforge lint-rules --all` 機械化檢查）：
  1. 一律使用 `subprocess.run([...], shell=False)`，並在檔案／網址參數前加上 `"--"`。
  2. 拒絕以 `"-"` 開頭的檔名（`startswith("-")`）以防旗標注入。
  3. 嚴禁寫死金鑰或個人本機路徑，憑證只從環境變數讀取。
  4. 所有交付維持 `HOLD` 待人工審核簽核。
- 安全範本：[flow_bridge_template.py](../examples/plugins/flow_bridge_template.py)、[colab_notebook_bridge_template.py](../examples/plugins/colab_notebook_bridge_template.py)、[blender_cli_bridge_template.py](../examples/plugins/blender_cli_bridge_template.py)、[comfyui_workflow_template.json](../examples/plugins/comfyui_workflow_template.json)。
