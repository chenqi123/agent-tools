from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "raw_data.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "skills"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pseudo agent skill folders from data/raw_data.json.",
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_PATH),
        help="Path to raw_data.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write pseudo skill folders into.",
    )
    parser.add_argument(
        "--keep-extra",
        action="store_true",
        help="Keep pre-existing extra directories under output-dir instead of deleting them.",
    )
    return parser.parse_args()


def _load_rows(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("raw_data.json must contain a list")
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Entry #{index} must be an object")
        name = str(item.get("name") or "").strip()
        description = str(item.get("description") or "").strip()
        display_name = str(item.get("displayName") or "").strip()
        if not name:
            raise ValueError(f"Entry #{index} is missing a non-empty name")
        if name in seen:
            raise ValueError(f"Duplicate skill name found: {name}")
        seen.add(name)
        rows.append(
            {
                "name": name,
                "display_name": display_name,
                "description": description,
            }
        )
    return rows


def _render_skill_markdown(*, worker_name: str, display_name: str, description: str) -> str:
    skill_name = display_name or worker_name
    lines = [
        "---",
        f'name: "{skill_name.replace(chr(34), chr(39))}"',
        f'description: "{description.replace(chr(34), chr(39))}"',
        "---",
        "",
        f"# {skill_name}",
        "",
        f"Worker ID: `{worker_name}`",
    ]
    if description:
        lines.extend(["", description])
    return "\n".join(lines).strip() + "\n"


def build_pseudo_skills(*, input_path: Path, output_dir: Path, keep_extra: bool) -> int:
    rows = _load_rows(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_dirs = {str(row["name"]) for row in rows}

    if not keep_extra:
        for child in output_dir.iterdir():
            if child.name.startswith("."):
                continue
            if child.name in expected_dirs:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    for row in rows:
        worker_name = str(row["name"])
        skill_dir = output_dir / worker_name
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_md = _render_skill_markdown(
            worker_name=worker_name,
            display_name=str(row["display_name"]),
            description=str(row["description"]),
        )
        (skill_dir / "SKILL.md").write_text(skill_md, encoding="utf-8")
        metadata = {
            "name": worker_name,
            "displayName": str(row["display_name"]),
            "description": str(row["description"]),
            "source": str(input_path.resolve()),
        }
        (skill_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return len(rows)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    count = build_pseudo_skills(
        input_path=input_path,
        output_dir=output_dir,
        keep_extra=bool(args.keep_extra),
    )
    print(f"Generated {count} pseudo skills in {output_dir}")


if __name__ == "__main__":
    main()
