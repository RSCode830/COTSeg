"""Standard-library source checks only: no framework, model or dataset execution."""
import ast
import json
from pathlib import Path
import re


def main():
    root = Path(__file__).resolve().parent
    sources = sorted(root.rglob("*.py"))
    trees = {path: ast.parse(path.read_text(encoding="utf-8"), filename=str(path)) for path in sources}
    for path, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:
                parent = path.parent
                for _ in range(node.level - 1):
                    parent = parent.parent
                target = parent.joinpath(*(node.module or "").split("."))
            elif node.module and node.module.startswith("cotseg"):
                target = root.joinpath(*node.module.split("."))
            else:
                continue
            assert target.with_suffix(".py").is_file() or (target/"__init__.py").is_file(), (path, node.lineno)
    config = json.loads((root/"config.json").read_text(encoding="utf-8"))
    model = config["model"]
    cls = next(node for node in trees[root/"cotseg/model.py"].body if isinstance(node, ast.ClassDef) and node.name == "COTSeg")
    constructor = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    assert set(model) <= {arg.arg for arg in constructor.args.args if arg.arg != "self"}
    assert model["dimension"] % model["heads"] == 0 and model["dimension"] % 8 == 0
    assert model["num_classes"] == len(config["class_names"]) and min(model["in_channels"]) > 0
    assert len(model["in_channels"]) == len(config["data"]["normalization"])
    for channels, normalization in zip(model["in_channels"], config["data"]["normalization"]):
        assert len(normalization["mean"]) == len(normalization["std"]) == channels and min(normalization["std"]) > 0
    assert config["loss"]["ignore_index"] == config["data"]["ignore_index"]
    assert config["training"]["epochs"] == 150 and config["training"]["lr"] == .0001
    assert model["dimension"] == 256 and model["heads"] == 8 and model["topology_layers"] == 2
    assert all(not Path(config["data"][key]).is_absolute() for key in ("train", "val", "test") if config["data"].get(key))
    for path in root.rglob("*.md"):
        for href in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if "://" not in href and not href.startswith("#"):
                assert (path.parent/href.split("#")[0]).exists(), (path, href)
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".md", ".json", ".txt"):
            assert not re.search("[\u4e00-\u9fff\ufffd]", path.read_text(encoding="utf-8")), path
    status = {"status": "passed", "python_files": len(sources),
              "scope": "AST, local imports, configuration compatibility and documentation links",
              "model_imported": False, "model_executed": False, "gpu_probed": False,
              "numerical_validation": "not_executed"}
    (root/"SOURCE_CHECKS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
