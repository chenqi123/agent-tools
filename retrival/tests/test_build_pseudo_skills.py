from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from demo.build_pseudo_skills import build_pseudo_skills


class BuildPseudoSkillsTests(unittest.TestCase):
    def test_build_pseudo_skills_creates_skill_dirs_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "raw_data.json"
            output_dir = root / "skills"
            input_path.write_text(
                json.dumps(
                    [
                        {
                            "name": "weather",
                            "displayName": "天气查询",
                            "description": "获取当前天气和预报",
                            "queries": ["北京天气"],
                        },
                        {
                            "name": "search",
                            "displayName": "",
                            "description": "搜索技能",
                            "queries": ["搜一下"],
                        },
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            count = build_pseudo_skills(
                input_path=input_path,
                output_dir=output_dir,
                keep_extra=False,
            )

            self.assertEqual(count, 2)
            self.assertTrue((output_dir / "weather" / "SKILL.md").exists())
            self.assertTrue((output_dir / "search" / "SKILL.md").exists())
            skill_text = (output_dir / "weather" / "SKILL.md").read_text(encoding="utf-8")
            self.assertIn('name: "天气查询"', skill_text)
            self.assertIn('description: "获取当前天气和预报"', skill_text)
            metadata = json.loads((output_dir / "weather" / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["name"], "weather")
            self.assertEqual(metadata["displayName"], "天气查询")


if __name__ == "__main__":
    unittest.main()
