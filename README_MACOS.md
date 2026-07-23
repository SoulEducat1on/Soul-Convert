# Pixel Converter：macOS / PyCharm 运行说明

项目需要 Python、NumPy、Pillow 和 PyQt6。请不要使用 macOS 自带解释器直接运行；
本项目已经在根目录建立了独立环境 `.venv`。

## 在 PyCharm 中运行

1. 用 PyCharm 打开整个 `convert` 文件夹，而不是只打开 `main.py`。
2. 打开 **PyCharm → Settings… → Project: convert → Python Interpreter**。
3. 点击 **Add Interpreter → Add Local Interpreter → Existing**。
4. 选择项目中的 `.venv/bin/python`。
5. 打开 `main.py`，点击右上角的 **main ▶**。

运行配置需要满足：

- Script path：`$PROJECT_DIR$/main.py`
- Working directory：`$PROJECT_DIR$`
- Python interpreter：`$PROJECT_DIR$/.venv/bin/python`

## 不使用 PyCharm

在 Finder 中双击 `run_macos.command` 即可启动。首次双击如果 macOS 阻止运行，
请按住 Control 点击文件，选择“打开”，再确认“打开”。

也可以在“终端”中执行：

```bash
cd /path/to/convert
./run_macos.command
```
