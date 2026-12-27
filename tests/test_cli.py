import json
import re
import tomllib

import numpy as np
import pytest
from conftest import ROOT

import reelforge
from reelforge import cli, skills
from reelforge.backends import JobSpec
from reelforge.backends.registry import BACKENDS, backend
from reelforge.media import write_image


def test_backends_lists_every_backend(capsys):
    assert cli.main(["backends"]) == 0
    assert set(json.loads(capsys.readouterr().out)) == set(BACKENDS)
    for name in BACKENDS:
        assert backend(name, ROOT / "out").name == name


def test_lock_then_plan(tmp_path, capsys):
    for name, v in (("a.png", 10), ("b.png", 200)):
        write_image(tmp_path / name, np.full((16, 16, 3), v, np.uint8))
    assert cli.main(["lock", str(tmp_path / "a.png"), str(tmp_path / "b.png")]) == 0
    frames = json.loads(capsys.readouterr().out)
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"id": "s1", "project": "demo", "kind": "video", "prompt": "a door opens in the wind", "width": 704, "height": 1280,
                               "num_frames": 81, "frames": frames}), encoding="utf-8")
    for name in ("flow", "colab", "comfy_remote", "comfy_local", "diffusers_local"):
        assert cli.main(["plan", name, str(job), "--out", str(tmp_path / "out")]) == 0, name
        assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert cli.main(["plan", "manim", str(job)]) == 1 and "cannot render kind video" in capsys.readouterr().err
    assert cli.main(["submit", "flow", str(job), "--out", str(tmp_path / "out")]) == 1 and "FlowTransport" in capsys.readouterr().err


def test_tools_are_reachable(capsys):
    assert cli.main(["fx", str(ROOT / "examples/fx_scene.json")]) == 0
    assert cli.main(["manim", str(ROOT / "examples/manim_bars.json")]) == 0
    assert cli.main(["copy", "short_drama", "--text", "真人真事"]) == 1
    capsys.readouterr()
    for tool in cli.TOOLS:
        with pytest.raises(SystemExit) as e:
            cli.main([tool, "--help"])
        assert e.value.code == 0


def test_version_is_the_same_everywhere():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    release = json.loads((ROOT / "GITHUB_METADATA_BILINGUAL.json").read_text(encoding="utf-8"))["release"]
    assert meta["name"] == "reelforge" and set(meta["scripts"]) == {"reelforge"} and len(set(meta["scripts"].values())) == 1
    assert "publish" not in meta["optional-dependencies"] and meta["version"] == reelforge.__version__ == release["tag"].removeprefix("v")
    assert f"v{meta['version']}" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def test_github_metadata_fits_the_limits():
    d = json.loads((ROOT / "GITHUB_METADATA_BILINGUAL.json").read_text(encoding="utf-8"))
    assert len(d["repository"]["description"]) <= 350 and 5 <= len(d["repository"]["topics"]) <= 20
    assert all(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,49}", t) for t in d["repository"]["topics"])
    assert "## 繁體中文" in d["release"]["notes"] and "## English" in d["release"]["notes"]


@pytest.mark.parametrize("path", sorted(skills.SKILLS.glob("*/SKILL.md")), ids=lambda p: p.parent.name)
def test_skill_is_short_and_every_command_exists(path):
    text = path.read_text(encoding="utf-8")
    head = re.match(r"---\nname: (\S+)\ndescription: (.+)\n---\n", text)
    assert head and head[1] == path.parent.name and len(head[2]) <= 1024 and len(text.splitlines()) <= 90
    known = {"backends", "lock", "plan", "submit", "assemble", "schema", *cli.TOOLS}
    used = re.findall(r"^reelforge (\S+)", text, re.M)
    assert used and set(used) <= known
    for flag_line in re.findall(r"^reelforge (?:plan|submit) (\S+)", text, re.M):
        assert flag_line in BACKENDS
    for rel in re.findall(r"`((?:reelforge|examples|tools)/[\w./]+)`", text):
        assert (ROOT / rel).exists(), rel


def test_nothing_asks_pip_for_a_package_that_is_not_on_pypi():
    """Somebody else could take the free name. Until it is ours, pip gets the tagged source."""
    files = [p for d in ("reelforge", "docs", "notebooks", "examples") for p in (ROOT / d).rglob("*") if p.suffix in (".py", ".md", ".ipynb")] + list(ROOT.glob("README*.md"))
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert "uvx" not in text and not re.search(r"""pip install [^\n`]*(?<!/)reelforge(?!\S* @ git\+)""", text), p
    assert reelforge.requirement("ffmpeg") == f'"reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v{reelforge.__version__}"'


def test_skills_install_copies_everything_and_overwrites_nothing(tmp_path, capsys):
    dest = tmp_path / "新的" / "skills"
    mine = dest / "cloud-video-production/SKILL.md"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine", encoding="utf-8")
    names = sorted(p.relative_to(skills.SKILLS).as_posix() for p in skills.SKILLS.glob("*/SKILL.md"))
    assert cli.main(["skills", "install", "--dest", str(dest)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["skipped"] == ["cloud-video-production/SKILL.md"] and sorted(r["installed"] + r["skipped"]) == names and mine.read_text(encoding="utf-8") == "mine"
    assert all((dest / n).read_bytes() == (skills.SKILLS / n).read_bytes() for n in r["installed"])
    assert cli.main(["skills", "install", "--dest", str(dest)]) == 0
    assert json.loads(capsys.readouterr().out) == {"installed": [], "skipped": names} and sorted(p.name for p in tmp_path.iterdir()) == ["新的"]
    with pytest.raises(SystemExit):
        cli.main(["skills", "install"])  # no default folder


def test_docs_are_bilingual_and_links_resolve():
    assert len(list(skills.SKILLS.glob("*/SKILL.md"))) == 5
    for name in ("README.md", "README.zh-TW.md", "CHANGELOG.md", "CONTRIBUTING.md", "SECURITY.md",
                 "docs/SKILLS_SHOWCASE.md", "docs/COMPARISON.md", "docs/TESTED.md", "docs/PLUGINS.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        if not name.startswith("README"):
            assert "## 繁體中文" in text and "## English" in text, name
        for link in re.findall(r"\]\((?!https?:|#)([^)#]+)", text):
            assert ((ROOT / name).parent / link).exists(), (name, link)


def test_job_examples_validate():
    for p in (ROOT / "examples").glob("job_*.json"):
        JobSpec.model_validate_json(p.read_bytes())


def test_readme_languages_match():
    langs = ("README.md", "README.zh-TW.md", "README.zh-CN.md", "README.ja.md", "README.ko.md", "README.es.md")
    for fn in langs:
        assert (ROOT / fn).is_file(), f"missing multilingual README: {fn}"
    en, zh = ((ROOT / n).read_text(encoding="utf-8") for n in ("README.md", "README.zh-TW.md"))
    for fn in langs:
        t = (ROOT / fn).read_text(encoding="utf-8")
        assert f'pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v{reelforge.__version__}"' in t and "[mcp]" not in t
        assert "README.md" in t.splitlines()[0] or "**English**" in t.splitlines()[0]
        assert "README.zh-TW.md" in t.splitlines()[0] or "**繁體中文**" in t.splitlines()[0]
    assert not re.search("[\u3000-\u9fff]", en.split("\n", 1)[1]), "README.md is English only, below the line that switches the language"
    for text in (en, zh):
        assert "docs/TESTED.md" in text and "not recorded" not in text and "無紀錄" not in text
    assert re.findall(r"^#+ ", en, re.M) == re.findall(r"^#+ ", zh, re.M) and re.findall(r"^reelforge .*?(?=  |$)", en, re.M) == re.findall(r"^reelforge .*?(?=  |$)", zh, re.M)
    assert re.findall(r"!\[.*?\]\((.*?)\)", en) == re.findall(r"!\[.*?\]\((.*?)\)", zh)


def test_demo_pictures_are_small_and_used():
    pictures = sorted((ROOT / "docs/demos").iterdir())
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(pictures) == 5 and sum(p.stat().st_size for p in pictures) < 3 * 1024**2
    assert all(p.name in text for p in pictures)


def test_brief_and_meta_examples_validate():
    from reelforge.pipeline.autopilot import Brief
    from reelforge.publish import Meta
    Brief.model_validate_json((ROOT / "examples/brief.json").read_bytes())
    Meta.model_validate_json((ROOT / "examples/publish_meta.json").read_bytes())
