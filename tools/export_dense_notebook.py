"""Build a single-file Kaggle copy from the current checkout, without a git push."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "modal_grepo.py",
    "modal_transfer.py",
    "tools/modal_workflow.py",
    "tools/dense_inputs.py",
    "tools/dense_retrieval.py",
    "tools/modal_pipeline.py",
    "GNN_Joint_Train/bugloc_data.py",
    "GNN_Joint_Train/grepo_progress.py",
    "configs/repos/manual_eval_9.txt",
    "configs/paths.modal.env",
]


def export():
    notebook = json.loads((ROOT / "dense_retrieval.ipynb").read_text(encoding="utf8"))
    cells = notebook["cells"]
    cells[0]["source"][-1] = (
        "On Kaggle, enable Internet and attach `MODAL_TOKEN_ID_lv` and `MODAL_TOKEN_SECRET_lv`. "
        "The project files are bundled in the collapsed setup cell. "
        "CodeSage and CodeRankEmbed load their publishers' custom Hugging Face code."
    )
    setup = next(cell for cell in cells if "project-setup" in cell["metadata"].get("tags", []))
    # The shared launcher mounts two extra directories for training jobs.
    lines = [
        'project = work / "project"',
        'for folder in ("examples/commands", "third_party/DyGLib"):',
        '    (project / folder).mkdir(parents=True, exist_ok=True)',
        'def write_source(name, source):',
        '    path = project / name',
        '    path.parent.mkdir(parents=True, exist_ok=True)',
        '    path.write_text(source, encoding="utf8")',
    ]
    for name in FILES:
        source = (ROOT / name).read_text(encoding="utf8")
        lines.append(f"write_source({name!r}, {source!r})")
    lines.append('print("Bundled project directory", project)')
    setup["source"] = [line + "\n" for line in lines]
    setup["metadata"]["jupyter"] = {"source_hidden": True}
    output = ROOT / "runs/dense_retrieval_kaggle.ipynb"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf8")
    print(output)


if __name__ == "__main__":
    export()
