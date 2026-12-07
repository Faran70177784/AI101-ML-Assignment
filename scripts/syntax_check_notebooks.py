import json, ast, os, sys

root = r"C:\Users\alifa\.gemini\antigravity\scratch\AI101-ML-Assignment"
nbs = [
    "B1_Fake_Job_Postings/B1_notebook.ipynb",
    "B2_Wine_Review_Scores/B2_notebook.ipynb",
    "C1_English_Urdu_Translation/C1_notebook.ipynb",
    "C2_News_Summarisation/C2_notebook.ipynb"
]

all_ok = True
for rel in nbs:
    p = os.path.join(root, rel.replace("/", os.sep))
    with open(p, "r", encoding="utf-8") as f:
        nb = json.load(f)
    errs = 0
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(l for l in c["source"] if not l.lstrip().startswith("!"))
            try:
                ast.parse(src)
            except SyntaxError as e:
                print(f"[SYNTAX ERR] {rel} cell {idx}: {e}")
                errs += 1
                all_ok = False
    ncells = len(nb["cells"])
    print(f"[{'OK' if errs == 0 else 'FAIL'}] {rel}: {ncells} cells, {errs} syntax errors")
sys.exit(0 if all_ok else 1)
