"""Move complete secondary branches while preserving their numerical outcomes."""
from pathlib import Path
import re
import json

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "manuscript"
INPUT = re.compile(r"\\input\{([^}]+)\}")
LABEL = re.compile(r"\\label\{([^}]+)\}")
REF = re.compile(r"\\(eqref|ref|autoref)\{([^}]+)\}")


def closure(starts):
    out = {}
    def visit(name):
        if name in out or name == "preamble":
            return
        text = (M / (name + ".tex")).read_text()
        out[name] = text
        for sub in INPUT.findall(text):
            visit(sub)
    for start in starts:
        visit(start)
    return out


def move_branch(start, tag, existing_supp):
    branch = closure([start])
    existing_labels = {lab for text in existing_supp.values() for lab in LABEL.findall(text)}
    # Already present tables need only a reference, not a duplicate table.
    reused = {}
    for name, text in branch.items():
        if name.startswith("tables/"):
            labels = set(LABEL.findall(text))
            for old_name, old_text in existing_supp.items():
                if labels and labels == set(LABEL.findall(old_text)):
                    reused[name] = old_name
                    break
    collisions = {lab: f"{tag}-{lab}" for name, text in branch.items()
                  if name not in reused for lab in LABEL.findall(text)
                  if lab in existing_labels}
    mapping = {name: reused.get(name, "supplement_sections/novelty_" + name)
               for name in branch}
    for name, text in branch.items():
        if name in reused:
            continue
        text = INPUT.sub(lambda m: r"\input{" + mapping[m[1]] + "}", text)
        text = LABEL.sub(lambda m: r"\label{" + collisions.get(m[1], m[1]) + "}", text)
        text = REF.sub(lambda m: "\\" + m[1] + "{" + collisions.get(m[2], m[2]) + "}", text)
        path = M / (mapping[name] + ".tex")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return mapping[start], {"source": start, "mapping": mapping, "renamed_duplicate_labels": collisions}


def main():
    receipt = ROOT / "novelty/section_relocation.json"
    if receipt.exists():
        raise SystemExit("Relocation already completed; do not overwrite edited sections.")
    existing = closure(["supplement"])
    prediction, a = move_branch("revision_prediction_extension", "prediction", existing)
    recorded, b = move_branch("revision_recorded_extension", "recorded", existing)
    supp = (M / "supplement.tex").read_text()
    marker = r"\input{supplement_sections/theory_appendix}"
    supp = supp.replace(marker,
        r"\input{" + prediction + "}\n" + r"\input{" + recorded + "}\n" + marker)
    (M / "supplement.tex").write_text(supp)
    main_text = (M / "manuscript.tex").read_text()
    main_text = main_text.replace(r"\input{revision_recorded_extension}" + "\n", "")
    (M / "manuscript.tex").write_text(main_text)
    receipt.write_text(json.dumps({"branches": [a, b], "outcomes_removed": False}, indent=2) + "\n")
    print(json.dumps({"moved_sections": [prediction, recorded], "preserved_branch_files": len(a["mapping"]) + len(b["mapping"])}))


if __name__ == "__main__":
    main()
