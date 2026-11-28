"""Print a release's change list as Markdown, from its version commit.

The version commit for X.Y.Z is the latest commit whose subject starts with
"Version X.Y.Z:". Its body is grouped by plain heading lines followed by
"- " bullets, wrapped with two-space indents:

    Measuring
    - A selection readout at the bottom right of the 3D view and in
      Analyze > Selection.

That becomes "### Measuring" and one bullet per line. Trailers such as
Co-Authored-By are left out. Prints nothing when there is no such commit, so
the release notes then carry only the downloads.

    python3 tools/release_changes.py 0.13.0 >> notes.md
"""

import re
import subprocess
import sys

TRAILER = re.compile(r"^[A-Za-z-]+: \S")


def version_commit_body(version, rev="HEAD"):
    out = subprocess.run(
        ["git", "log", "--format=%x1e%B", "--fixed-strings",
         f"--grep=Version {version}:", rev],
        check=True, capture_output=True, text=True).stdout
    for message in out.split("\x1e"):   # newest first
        lines = message.strip("\n").splitlines()
        if lines and lines[0].startswith(f"Version {version}:"):
            return lines[1:]
    return []


def to_markdown(version, body):
    blocks = []                         # ("head", text) or ("item", text)
    for line in body:
        if not line.strip():
            continue
        if line.startswith("- "):
            blocks.append(["item", line[2:].strip()])
        elif line.startswith("  ") and blocks and blocks[-1][0] == "item":
            blocks[-1][1] += " " + line.strip()
        elif TRAILER.match(line):
            continue
        else:
            blocks.append(["head", line.strip()])
    if not any(kind == "item" for kind, _ in blocks):
        return ""
    out = [f"## What's new in {version}"]
    for kind, text in blocks:
        if kind == "head":
            out += ["", f"### {text}"]
        else:
            if out[-1].startswith("###") or out[-1].startswith("##"):
                out.append("")
            out.append(f"- {text}")
    return "\n".join(out) + "\n"


def main():
    version = sys.argv[1]
    rev = sys.argv[2] if len(sys.argv) > 2 else "HEAD"
    sys.stdout.write(to_markdown(version, version_commit_body(version, rev)))


if __name__ == "__main__":
    main()
