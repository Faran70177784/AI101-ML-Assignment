"""
Executes a Jupyter notebook cleanly using nbclient and saves all outputs in-place.
Uses WindowsSelectorEventLoopPolicy for ZMQ compatibility on Windows.
"""

import sys
import os
import asyncio
import nbformat
from nbclient import NotebookClient

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

def execute_nb(nb_path, timeout=600):
    nb_path = os.path.abspath(nb_path)
    nb_dir = os.path.dirname(nb_path)
    print(f"[+] Executing notebook: {nb_path}")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": nb_dir}}
    )
    client.execute()

    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)
    print(f"[✓] Executed and saved cleanly: {nb_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python execute_notebook.py <path_to_notebook.ipynb>")
        sys.exit(1)
    for path in sys.argv[1:]:
        execute_nb(path)
