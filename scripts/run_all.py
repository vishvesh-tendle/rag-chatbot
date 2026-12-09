"""Start the API and the Streamlit UI together. Ctrl+C stops both.

Usage (from the project root):
    python -m scripts.run_all
"""
import signal
import subprocess
import sys
import time

API_PORT = 8000
UI_PORT = 8501


def _stop(signum, frame):
    # Treat `kill` (SIGTERM) like Ctrl+C so both child servers are always shut down.
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGTERM, _stop)
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", str(API_PORT)]
    )
    ui = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py",
         "--server.address", "127.0.0.1", "--server.port", str(UI_PORT),
         "--browser.gatherUsageStats", "false"]
    )
    print(f"\nAPI docs: http://localhost:{API_PORT}/docs\nChat UI:  http://localhost:{UI_PORT}\n")

    try:
        while api.poll() is None and ui.poll() is None:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for proc in (api, ui):
            if proc.poll() is None:
                proc.terminate()
        for proc in (api, ui):
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
