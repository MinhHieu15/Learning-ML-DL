"""Study Hub: one daily reminder window for two study repos (Linear Algebra and ML/DL).

    pythonw tools/study_hub.py          # always show the window
    pythonw tools/study_hub.py --check  # show it only if a track has no commit today
    pythonw tools/study_hub.py --week   # also open the week summary
    pythonw tools/study_hub.py --track ml  # open on one track (la or ml)

Each track is a git repo with a ROADMAP.md day table (| Day | Study | Coding task | Commit |),
notebooks/dayN_*.ipynb and notes/dayN.md. Built from the Linear Algebra repo's tools/reminder.py.
"""

import datetime as dt
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path

HERE = Path(__file__).resolve().parent
ML_ROOT = HERE.parent
LA_ROOT = Path.home() / "OneDrive" / "Documents" / "Linear Algebra from scratch"
ICON = HERE / "study_hub.ico"
COURSES = HERE / "courses.local.json"  # links to paid course folders, never committed

BG, CARD, LINE = "#f6f8fa", "#ffffff", "#d0d7de"
TEXT, MUTED, LINK = "#1f2328", "#656d76", "#0969da"
GREEN, RED, EMPTY, AMBER = "#2da44e", "#cf222e", "#ebedf0", "#9a6700"
FONT = "Segoe UI"
S = 1.0  # display scaling, set in show()


def px(n):
    return int(n * S)


# ---------- prompts for Claude Code ----------

LA_FIX = """\
Day {day} of a "Linear Algebra from scratch" study repo (the current directory) has unfinished work.
The checker found:
{todo}

Fix exactly these items and nothing else:
- Failing tests: fix the code in linalg/ (not the tests) until `.venv/Scripts/python.exe -m pytest -q` passes.
- Empty tasks in notebooks/day{day:02d}_*.ipynb: write the code for each listed task into its empty code cell
  (the code cell right after that task's markdown). Follow the task text so the output matches its **Expected**.
  If the task says to write a function in linalg/, write it there with a plain for loop and no np.linalg.
  If it says to delete the @DAY{day} lines in tests/, do that.
- Saved errors: fix the code in those cells and clear their error output.
- 'Check yourself' not answered: add one Markdown cell right after the "## Check yourself" cell that answers
  each question in 1-2 short sentences.
- Unanswered notes in notes/day{day:02d}.md: under each listed "- question:" line, add the answer as
  "  - answer" (2 spaces, dash, space); a second line of the same answer starts with 4 spaces.

Rules: use NotebookEdit for notebook cells. Leave Bonus tasks alone. Short, simple English. Do not change other
days' files, README.md or ROADMAP.md. Do not commit. Run pytest at the end, then give a 3-line summary.
"""

LA_NEXT = """\
You are creating Day {n} of a 60-day "Linear Algebra from scratch" study repo (the current directory).
Day {prev} is finished. The learner studies in English; keep the English short and simple.

Read first:
- ROADMAP.md: the row for Day {n} in section 3 (Study, Coding task, Commit) and section "1b. How to study"
  (daily loop, the 3Blue1Brown chapter table, the Core/Bonus rule).
- notebooks/day{prev:02d}_*.ipynb and notes/day{prev:02d}.md: copy their style.
- linalg/ and tests/: the existing library code and test style.

Create:
1. notebooks/day{n:02d}_<short_topic>.ipynb (valid nbformat 4 JSON, kernelspec python3):
   - Title cell "# Day {n:02d} - <topic>": what to watch (the 3Blue1Brown chapter from the table first, if any,
     then the course videos from the Study column), then a short Goal.
   - A first code cell with the imports.
   - "## Core - <name>" section(s): about 45 minutes of work. Then "## Bonus - <name>": optional extras.
   - Each task is a markdown cell starting with "**<ID> - <short name>:**" (IDs like A1, A2, B1), then a one-line
     **Why**, the task, and **Expected:** with the exact output (run the numbers to be sure). Follow it with one
     empty code cell, or a function stub whose body is "...".
   - Last cell: "## Check yourself" with 4-5 questions, answered in a Markdown cell.
   - Easy to harder. Never include solutions.
2. If the Coding task asks for library functions: add them to the right linalg/*.py file as stubs with a docstring
   and `raise NotImplementedError`. Add tests in tests/ that compare against NumPy, each with a line `@DAY{n}` above
   it, where `DAY{n} = pytest.mark.skip(reason="Day {n}: delete the @DAY{n} lines when done")`. The notebook's last
   Core task tells the learner to delete those lines and run pytest.
3. notes/day{n:02d}.md in the style of notes/day{prev:02d}.md: a Watched line, "## Key ideas (in my own words)"
   with 4-6 prompts written as "- <question>:" (nothing after the colon), "## Worked examples by hand" with 2-3 small
   numbered exercises, and "## Still unclear" with "-".

Rules: do not change earlier days' files, README.md or ROADMAP.md. Do not commit. At the end run
`.venv/Scripts/python.exe -m pytest -q`; it must pass (new tests are skipped). Finish with a 3-line summary.
"""

ML_FIX = """\
Day {day} of a "Learning ML, DL and Computer Vision" study repo (the current directory) has unfinished work.
The checker found:
{todo}

Fix exactly these items and nothing else:
- Failing tests: fix the code in mlkit/ (not the tests) until `D:/ml-env/Scripts/python.exe -m pytest -q` passes.
- Empty tasks in notebooks/day{day:03d}_*.ipynb: write the code for each listed task into its empty code cell
  (the code cell right after that task's markdown). Follow the task text so the output matches its **Expected**.
  If the task says to write a function in mlkit/, write it there from scratch (NumPy or PyTorch only, not the
  library it is tested against). If it says to delete the @DAY{day} lines in tests/, do that.
- Saved errors: fix the code in those cells and clear their error output.
- 'Check yourself' not answered: add one Markdown cell right after the "## Check yourself" cell that answers
  each question in 1-2 short sentences.
- Unanswered notes in notes/day{day:03d}.md: under each listed "- question:" line, add the answer as
  "  - answer" (2 spaces, dash, space); a second line of the same answer starts with 4 spaces.

Rules: use NotebookEdit for notebook cells. Leave Bonus tasks alone. Short, simple English. Do not change other
days' files, README.md or ROADMAP.md. Do not commit. Run pytest at the end, then give a 3-line summary.
"""

ML_NEXT = """\
You are creating Day {n} of a 150-day "Learning ML, DL and Computer Vision" study repo (the current directory).
Day {prev} is finished. The learner studies in English; keep the English short and simple. The Python
environment is D:/ml-env (numpy, pandas, scikit-learn, scipy, matplotlib, seaborn, torch with CUDA on a 4 GB
RTX 3050, torchvision, opencv, ultralytics, timm, transformers). Each day is about 60 minutes.

Read first:
- ROADMAP.md: the row for Day {n} in section 3 (Study, Coding task, Commit), section "1b. How to study"
  (daily loop, course codes, the video table) and the phase it belongs to.
- notebooks/day{prev:03d}_*.ipynb and notes/day{prev:03d}.md: copy their style.
- mlkit/ and tests/: the existing library code and test style.

Create:
1. notebooks/day{n:03d}_<short_topic>.ipynb (valid nbformat 4 JSON, kernelspec name "ml-env"):
   - Title cell "# Day {n:03d} - <topic>": what to watch (the course lectures from the Study column, with their
     codes like PB 15 › 001, and any linked videos), then a short Goal.
   - A first code cell with "%load_ext autoreload", "%autoreload 2" and the imports.
   - "## Core - <name>" section(s): about 45 minutes of work. Then "## Bonus - <name>": optional extras.
   - Each task is a markdown cell starting with "**<ID> - <short name>:**" (IDs like A1, A2, B1), then a one-line
     **Why**, the task, and **Expected:** with the exact output (run the numbers in D:/ml-env to be sure; for
     training runs give a range). Follow it with one empty code cell, or a function stub whose body is "...".
   - Datasets come from sklearn, seaborn or torchvision and are stored under D:/datasets, never in the repo.
     Keep GPU memory under 4 GB.
   - Last cell: "## Check yourself" with 4-5 questions, answered in a Markdown cell.
   - Easy to harder. Never include solutions.
   - On a project day (**Pn day k**), the notebook is the lab log and the code goes in projects/<folder>/.
2. If the Coding task asks for library functions: add them to the right mlkit/*.py file as stubs with a docstring
   and `raise NotImplementedError`. Add tests in tests/ that compare against scikit-learn, PyTorch, SciPy or
   OpenCV, each with a line `@DAY{n}` above it, where
   `DAY{n} = pytest.mark.skip(reason="Day {n}: delete the @DAY{n} lines when done")`. The notebook's last Core
   task tells the learner to delete those lines and run pytest.
3. notes/day{n:03d}.md in the style of notes/day{prev:03d}.md: a Watched line, "## Key ideas (in my own words)"
   with 4-6 prompts written as "- <question>:" (nothing after the colon), "## Worked examples by hand" with 2-3
   small numbered exercises, and "## Still unclear" with "-".

Rules: do not change earlier days' files, README.md or ROADMAP.md. Do not commit. At the end run
`D:/ml-env/Scripts/python.exe -m pytest -q`; it must pass (new tests are skipped). Finish with a 3-line summary.
"""


# ---------- tracks ----------

class Track:
    def __init__(self, key, name, root, python, total, width, state, prompts, pytest_tool):
        self.key, self.name, self.root, self.python = key, name, Path(root), Path(python)
        self.total, self.width, self.state_path = total, width, Path(state)
        self.fix_prompt, self.next_prompt = prompts
        self.pytest_tool = pytest_tool  # allowed Bash pattern for Claude Code

    # --- git and files ---
    def run(self, *cmd, timeout=None):
        return subprocess.run(cmd, cwd=self.root, capture_output=True, text=True, timeout=timeout,
                              encoding="utf-8", errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def git(self, *args):
        return (self.run("git", *args).stdout or "").strip()

    def ok(self):
        return (self.root / "ROADMAP.md").exists()

    def dd(self, day):
        return f"{day:0{self.width}d}"

    def commit_dates(self):
        return set(self.git("log", "--since=70.days", "--date=short", "--format=%ad").split())

    def first_commit_date(self):
        first = self.git("log", "--reverse", "--date=short", "--format=%ad").split()
        return dt.date.fromisoformat(first[0]) if first else dt.date.today()

    def roadmap(self):
        """Day -> (study, task, commit message) from section 3, plus the video ranges (lo, hi, text)."""
        rows, chapters, in_schedule = {}, [], False
        for line in (self.root / "ROADMAP.md").read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                in_schedule = line.startswith("## 3")
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if in_schedule and len(cells) >= 4 and cells[0].isdigit():  # a task may contain "|", e.g. [A | I]
                rows[int(cells[0])] = (cells[1], " | ".join(cells[2:-1]), cells[-1].strip("`"))
            m = re.match(r"\|\s*(\d+)\s*[–-]\s*(\d+)\s*\|\s*(.+?)\s*\|$", line.strip())
            if m:
                chapters.append((int(m[1]), int(m[2]), m[3]))
        return rows, chapters

    def current_day(self):
        days = [int(m[1]) for p in (self.root / "notebooks").glob("day*.ipynb")
                if (m := re.match(r"day(\d+)", p.name))]
        return max(days, default=1)

    def notebook_report(self, day):
        """Task names of empty code cells and of cells that saved an error, plus
        whether the 'Check yourself' questions have an answer cell under them."""
        paths = list((self.root / "notebooks").glob(f"day{self.dd(day)}_*.ipynb"))
        if not paths:
            return None
        report = {"empty": [], "bonus_left": [], "errors": [], "answered": True}
        task, bonus = "setup", False
        cells = json.loads(paths[0].read_text(encoding="utf-8"))["cells"]
        for i, c in enumerate(cells):
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            if c["cell_type"] == "markdown":
                if src.lstrip().startswith("## "):
                    bonus = "bonus" in src.splitlines()[0].lower()
                m = re.match(r"\s*\*\*(?:Task )?([^*]+?)\*\*", src)
                if m:
                    task = re.split(r" [—-] ", m[1])[0].strip(" :")
                if src.lstrip().startswith("## Check yourself"):
                    report["answered"] = any(n["cell_type"] == "markdown" for n in cells[i + 1:])
                continue
            body = [l for l in src.splitlines() if l.strip() and not l.strip().startswith(("def ", "#"))]
            if all(l.strip() == "..." for l in body):
                report["bonus_left" if bonus else "empty"].append(task)  # Bonus never blocks
            if any(o.get("output_type") == "error" for o in c.get("outputs", [])):
                report["errors"].append(task)
        return report

    def note_blank_list(self, day):
        """The prompts in notes/dayN.md that end with ':' and have no answer."""
        path = self.root / "notes" / f"day{self.dd(day)}.md"
        if not path.exists():
            return None
        lines = path.read_text(encoding="utf-8").splitlines()
        blanks = []
        for i, line in enumerate(lines):
            if not re.match(r"^- .+:\s*$", line):
                continue
            answer = False
            for nxt in lines[i + 1:]:
                if nxt.startswith(("- ", "## ")):
                    break
                if nxt.strip():
                    answer = True
                    break
            if not answer:
                blanks.append(line[2:].rstrip(" :"))
        return blanks

    def add_readme_row(self, day, title):
        """Add 'day | title | links' to the README progress table if it isn't there yet."""
        path = self.root / "README.md"
        lines = path.read_text(encoding="utf-8").splitlines()
        if any(l.startswith(f"| {self.dd(day)} |") for l in lines):
            return False
        code = [f"[notebook](notebooks/{p.name})"
                for p in (self.root / "notebooks").glob(f"day{self.dd(day)}_*.ipynb")]
        lib = "linalg" if self.key == "la" else "mlkit"
        for f in self.git("status", "--short", "--", lib).splitlines():
            name = f[3:].strip()
            if name.endswith(".py") and not name.endswith("__init__.py"):
                code.append(f"[{Path(name).name}]({name})")
        row = f"| {self.dd(day)} | {title} | {' · '.join(code)} | [notes](notes/day{self.dd(day)}.md) |"
        start = next(i for i, l in enumerate(lines) if l.startswith("## Progress"))
        last = max(i for i, l in enumerate(lines) if i > start and l.startswith("|"))
        lines.insert(last + 1, row)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True

    def load_state(self):
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def save_state(self, state):
        try:
            self.state_path.write_text(json.dumps(state), encoding="utf-8")
        except OSError:
            pass

    def watch_items(self, day, study, chapters):
        raise NotImplementedError


def child(folder, prefix, sep="_"):
    if folder and folder.exists():
        return next((p for p in sorted(folder.iterdir()) if p.name.startswith(prefix + sep)), None)


def pretty(stem, limit=46):
    words = re.sub(r"^\d+[_ ]", "", stem).replace("_assignment", "").replace("-", " ").strip()
    words = words[:1].upper() + words[1:]
    return words if len(words) <= limit else words[:limit - 1] + "…"


class LATrack(Track):
    COURSE = Path(r"D:\Linear Algebra in ML")
    PLAYLIST = "https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab"

    def watch_items(self, day, study, chapters):
        items = []
        for lo, hi, text in chapters:
            if lo <= day <= hi:
                for ch in text.split("·"):
                    label = re.sub(r"\*", "", ch).replace("(Bonus)", "").strip()
                    items.append(("▶", "3B1B " + label, self.PLAYLIST))
        for part in study.split(";"):
            m = re.search(r"M(\d)\s*›\s*(\d+)(?:\s*›\s*([\d,\s]+))?", part)
            if not m:
                continue
            mod = f"{int(m[1]):02d}"
            section = child(child(child(self.COURSE, mod), mod), m[2])
            if not section:
                continue
            for n in re.findall(r"\d+", m[3] or ""):
                f = next(section.glob(f"{int(n):02d}_*.mp4"), None)
                if f:
                    items.append(("▶", pretty(f.stem), f))
            if "assignment" in part or not m[3]:
                for f in sorted(section.glob("*_assignment.html")):
                    items.append(("✎", pretty(f.stem), f))
        if not any(target != self.PLAYLIST for _, _, target in items):
            items.append(("•", re.sub(r"[*`]", "", study)[:60], None))
        return items


class MLTrack(Track):
    LOCAL = {"PB": Path(r"D:\ML bootcamp"), "PCV": Path(r"D:\Introduction to computer vision")}
    LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
    REF = re.compile(r"\b(PB|PCV|RR|AC|OC|AZ)(?:\s+(\d+)(?:\s*›\s*([\d,\s–-]+\d))?|\s*\(([^)]*)\))")

    def courses(self):
        try:
            return json.loads(COURSES.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    @staticmethod
    def lecture_numbers(text):
        nums = []
        for part in re.split(r",", text or ""):
            r = re.findall(r"\d+", part)
            if len(r) == 2:
                nums += range(int(r[0]), int(r[1]) + 1)
            elif r:
                nums.append(int(r[0]))
        return nums

    @staticmethod
    def section_dir(course, sec):
        folder = next((p for p in sorted(course.iterdir())
                       if p.is_dir() and re.match(rf"0*{sec}\D", p.name)), None) if course.exists() else None
        while folder:  # some downloads have the same folder nested inside itself
            subs = [p for p in folder.iterdir() if p.is_dir()]
            if len(subs) == 1 and not any(folder.glob("*.mp4")):
                folder = subs[0]
            else:
                break
        return folder

    def watch_items(self, day, study, chapters):
        items, courses = [], self.courses()
        for lo, hi, text in chapters:
            if lo == day:  # "watch before each phase": show them on the phase's first day only
                for label, url in self.LINK.findall(text):
                    items.append(("▶", label, url))
        for label, url in self.LINK.findall(study):
            if all(u != url for _, _, u in items):
                items.append(("▶", label, url))
        for code, sec, lectures, topic in self.REF.findall(self.LINK.sub(r"\1", study)):
            nums = self.lecture_numbers(lectures)
            if code in self.LOCAL and sec:
                folder = self.section_dir(self.LOCAL[code], int(sec))
                if not folder:
                    items.append(("•", f"{code} {sec} (folder not found)", None))
                    continue
                files = [f for n in nums for f in [next(folder.glob(f"{n:03d} *.mp4"), None)] if f]
                if files:
                    items += [("▶", f"{code} {sec} › " + pretty(f.stem), f) for f in files]
                else:
                    items.append(("▶", f"{code} {sec} · " + pretty(folder.name), folder))
            else:
                info = courses.get(code, {})
                label = (f"{code} {sec}" + (f" › {lectures.strip()}" if lectures else "")) if sec else f"{code}: {topic}"
                items.append(("▶", f"{label}  ({info.get('name', 'Drive')})", info.get("url")))
        if not items:
            items.append(("•", re.sub(r"[*`]", "", study)[:60] or "No video today", None))
        return items


def make_tracks():
    return [t for t in [
        LATrack("la", "Linear Algebra", LA_ROOT, LA_ROOT / ".venv" / "Scripts" / "python.exe", 60, 2,
                Path.home() / ".la_reminder.json", (LA_FIX, LA_NEXT),
                "Bash(.venv/Scripts/python.exe -m pytest:*)"),
        MLTrack("ml", "ML / DL / CV", ML_ROOT, Path(r"D:\ml-env\Scripts\python.exe"), 150, 3,
                Path.home() / ".ml_reminder.json", (ML_FIX, ML_NEXT),
                "Bash(D:/ml-env/Scripts/python.exe -m pytest:*)"),
    ] if t.ok()]


def title_of(commit_msg):
    t = commit_msg.split(":", 1)[-1].strip()
    first = t.split(" ", 1)[0]
    return t if "_" in first or first.isupper() else t[:1].upper() + t[1:]  # keep set_seed, PCA as written


def streak(dates):
    day = dt.date.today()
    if day.isoformat() not in dates:
        day -= dt.timedelta(days=1)
    n = 0
    while day.isoformat() in dates:
        n += 1
        day -= dt.timedelta(days=1)
    return n


def best_streak(dates):
    best = run_ = 0
    prev = None
    for d in sorted(dt.date.fromisoformat(x) for x in dates):
        run_ = run_ + 1 if prev and (d - prev).days == 1 else 1
        best, prev = max(best, run_), d
    return best


def proxy_problem():
    """If Claude Code is set to go through a local proxy (e.g. OmniRoute) that isn't running, say so."""
    try:
        settings = json.loads((Path.home() / ".claude" / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    url = os.environ.get("ANTHROPIC_BASE_URL") or settings.get("env", {}).get("ANTHROPIC_BASE_URL", "")
    m = re.match(r"https?://(localhost|127\.0\.0\.1)(?::(\d+))?", url)
    if not m:
        return None
    try:
        socket.create_connection(("127.0.0.1", int(m[2] or 80)), timeout=1).close()
        return None
    except OSError:
        return (f"Claude Code is set to use a local proxy at {url} (OmniRoute?), but it isn't running.\n"
                "Start it, then try again.")


# ---------- UI helpers ----------

def card(parent, title, right=None):
    outer = tk.Frame(parent, bg=LINE)
    outer.pack(fill="x", padx=14, pady=5)
    inner = tk.Frame(outer, bg=CARD, padx=12, pady=8)
    inner.pack(fill="x", padx=1, pady=1)
    head = tk.Frame(inner, bg=CARD)
    head.pack(fill="x")
    tk.Label(head, text=title, bg=CARD, fg=MUTED, font=(FONT, 9, "bold")).pack(side="left")
    if right is not None:
        tk.Label(head, textvariable=right, bg=CARD, fg=MUTED, font=(FONT, 9)).pack(side="right")
    return inner


def status_row(parent, name, ok, text):
    row = tk.Frame(parent, bg=CARD)
    row.pack(fill="x", pady=1)
    tk.Label(row, text="✓" if ok else "!", width=2, bg=CARD, fg=GREEN if ok else RED,
             font=(FONT, 10, "bold")).pack(side="left")
    tk.Label(row, text=name, width=9, anchor="w", bg=CARD, fg=TEXT, font=(FONT, 10)).pack(side="left")
    tk.Label(row, text=text, bg=CARD, fg=MUTED, font=(FONT, 10)).pack(side="left")


def dialog(root, title, width=440):
    win = tk.Toplevel(root, bg=CARD, padx=px(16), pady=px(12))
    win.title(title)
    win.attributes("-topmost", True)
    win.transient(root)
    set_icon(win)

    def line(text, color=TEXT, bold=False, size=10):
        lbl = tk.Label(win, text=text, bg=CARD, fg=color, anchor="w", justify="left", wraplength=px(width),
                       font=(FONT, size, "bold" if bold else "normal"))
        lbl.pack(fill="x")
        return lbl

    return win, line


def set_icon(win):
    try:
        win.iconbitmap(default=str(ICON)) if isinstance(win, tk.Tk) else win.iconbitmap(str(ICON))
    except tk.TclError:
        pass


def claude_task(win, status, buttons, track, prompt, label, on_done):
    """Run Claude Code headless on `prompt` in the track's repo, show a timer in `status`,
    then call on_done(output) back in the UI thread."""
    claude = shutil.which("claude")
    problem = (None if claude else "Claude Code (the 'claude' command) was not found. Ask Claude in chat instead.") \
        or proxy_problem()
    if problem:
        status.config(text="✗ " + problem, fg=RED)
        return
    for b in buttons:
        b.config(state="disabled")
    win.protocol("WM_DELETE_WINDOW", lambda: None)  # don't close while Claude works
    result, t0 = {}, dt.datetime.now()

    def work():
        try:
            p = subprocess.run(
                [claude, "-p", "--permission-mode", "acceptEdits", "--allowedTools",
                 "Read,Write,Edit,NotebookEdit,Glob,Grep," + track.pytest_tool],
                input=prompt, cwd=track.root, capture_output=True, encoding="utf-8", errors="replace",
                timeout=20 * 60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            result["ok"] = p.returncode == 0
            result["out"] = (p.stdout or p.stderr).strip()
        except subprocess.TimeoutExpired:
            result["out"] = "Timed out after 20 minutes."
        except OSError as e:
            result["out"] = str(e)

    def poll():
        if "out" not in result:
            secs = int((dt.datetime.now() - t0).total_seconds())
            status.config(text=f"{label}…  {secs // 60}:{secs % 60:02d}", fg=MUTED)
            win.after(1000, poll)
            return
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        for b in buttons:
            b.config(state="normal")
        if not result.get("ok"):
            hint = "\n\nOpen a terminal, run: claude auth login\nThen press the button again." \
                if re.search(r"authenticat|log ?in", result["out"], re.I) else ""
            status.config(text="✗ Claude could not finish:\n" + result["out"][-400:] + hint, fg=RED)
            return
        on_done(result["out"])

    threading.Thread(target=work, daemon=True).start()
    poll()


# ---------- windows ----------

def week_window(root, tracks):
    today = dt.date.today()
    monday = today - dt.timedelta(days=today.weekday())
    week = [monday + dt.timedelta(days=i) for i in range(7)]
    win, line = dialog(root, "Week summary")
    line(f"WEEK OF {monday.strftime('%d %b').upper()}", MUTED, True, 9)

    for t in tracks:
        dates, day = t.commit_dates(), t.current_day()
        active = sum(d.isoformat() in dates for d in week if d <= today)
        line(f"\n{t.name.upper()}", MUTED, True, 9)
        line(f"{active} of {today.weekday() + 1} days active", TEXT, True, 14)
        grid = tk.Canvas(win, width=px(7 * 34), height=px(44), bg=CARD, highlightthickness=0)
        grid.pack(anchor="w", pady=(4, 4))
        for i, d in enumerate(week):
            fill = GREEN if d.isoformat() in dates else (EMPTY if d <= today else CARD)
            grid.create_rectangle(px(i * 34), 0, px(i * 34 + 28), px(28), fill=fill, outline=LINE)
            grid.create_text(px(i * 34 + 14), px(38), text="MTWTFSS"[i], fill=MUTED, font=(FONT, 8))
        behind = (today - t.first_commit_date()).days + 1 - day
        finish = today + dt.timedelta(days=t.total - day)
        line(f"   Streak {streak(dates)} days · best {best_streak(dates)} · Day {day} of {t.total} "
             f"({100 * (day - 1) // t.total}% done)")
        if behind > 0:
            line(f"   {behind} day(s) behind one-day-per-day. Steady beats fast.", AMBER)
        else:
            line("   On schedule ✓", GREEN)
        line(f"   One day per day from now: done on {finish.strftime('%d %b %Y')}", MUTED)
        log = t.git("log", f"--since={monday.isoformat()}T00:00:00", "--date=format:%a", "--format=%ad  %s")
        for l in log.splitlines()[:6]:
            line("   " + l, MUTED)
    tk.Button(win, text="Close", command=win.destroy, padx=10).pack(anchor="e", pady=(10, 0))


def build_track(root, body, t, reload):
    """Fill `body` with the daily view of one track."""
    rows, chapters = t.roadmap()
    day = t.current_day()
    study, task, commit_msg = rows.get(day, ("", "", ""))
    dates = t.commit_dates()
    today = dt.date.today()
    committed = today.isoformat() in dates
    state = t.load_state()

    head = tk.Frame(body, bg=BG, padx=14, pady=6)
    head.pack(fill="x")
    top = tk.Frame(head, bg=BG)
    top.pack(fill="x")
    tk.Label(top, text=f"DAY {day} / {t.total}", bg=BG, fg=MUTED, font=(FONT, 9, "bold")).pack(side="left")
    tk.Label(top, text=today.strftime("%a %d %b"), bg=BG, fg=MUTED, font=(FONT, 9)).pack(side="right")
    tk.Label(head, text=title_of(commit_msg) or "Not in the roadmap", bg=BG, fg=TEXT, font=(FONT, 16, "bold"),
             anchor="w", justify="left", wraplength=px(470)).pack(fill="x")

    bar = tk.Canvas(head, width=px(470), height=px(6), bg=EMPTY, highlightthickness=0)
    bar.pack(anchor="w", pady=(6, 8))
    bar.create_rectangle(0, 0, px(470) * (day - 1) / t.total, px(6), fill=GREEN, width=0)

    grid_row = tk.Frame(head, bg=BG)
    grid_row.pack(fill="x")
    grid = tk.Canvas(grid_row, width=px(14 * 16), height=px(14), bg=BG, highlightthickness=0)
    grid.pack(side="left")
    for i in range(14):
        d = (today - dt.timedelta(days=13 - i)).isoformat()
        grid.create_rectangle(px(i * 16), 0, px(i * 16 + 12), px(12), width=0,
                              fill=GREEN if d in dates else EMPTY)
    tk.Label(grid_row, text=f"  {streak(dates)}-day streak", bg=BG, fg=TEXT,
             font=(FONT, 10, "bold")).pack(side="left")

    tk.Label(body, text="✓  Committed today" if committed else "●  No commit yet today",
             bg=GREEN if committed else RED, fg="white", font=(FONT, 11, "bold"),
             pady=6).pack(fill="x", padx=14, pady=(0, 5))

    # watch
    items = t.watch_items(day, study, chapters)
    seen = set(state.get(str(day), []))
    labels = {l for _, l, _ in items}
    count = tk.StringVar(value=f"{len(seen & labels)}/{len(items)}")
    watch = card(body, "WATCH", count)

    def toggle(label, var):
        done = set(state.get(str(day), []))
        done.add(label) if var.get() else done.discard(label)
        state[str(day)] = sorted(done)
        count.set(f"{len(done & labels)}/{len(items)}")
        t.save_state(state)

    for icon, label, target in items:
        row = tk.Frame(watch, bg=CARD)
        row.pack(fill="x")
        var = tk.BooleanVar(value=label in seen)
        tk.Checkbutton(row, variable=var, bg=CARD, activebackground=CARD,
                       command=lambda l=label, v=var: toggle(l, v)).pack(side="left")
        lbl = tk.Label(row, text=f"{icon}  {label}", bg=CARD, font=(FONT, 10),
                       fg=LINK if target else TEXT, cursor="hand2" if target else "")
        lbl.pack(side="left")
        if target:
            lbl.bind("<Button-1>", lambda e, tg=target: os.startfile(str(tg)))

    # do
    do = card(body, "DO")
    nbr, blanks = t.notebook_report(day), t.note_blank_list(day)
    cells = None if nbr is None else len(nbr["empty"])
    status_row(do, "Notebook", cells == 0,
               "not created" if cells is None else "done" if cells == 0 else f"{cells} cell(s) left")
    nb_blanks = None if blanks is None else len(blanks)
    status_row(do, "Notes", nb_blanks == 0,
               "not created" if nb_blanks is None else "done" if nb_blanks == 0 else f"{nb_blanks} question(s) left")
    status_row(do, "Commit", committed, commit_msg)

    changed = t.git("status", "--short").splitlines()
    if changed:
        tk.Label(body, text=f"{len(changed)} file(s) changed but not committed", bg=BG, fg=RED,
                 font=(FONT, 9)).pack(anchor="w", padx=16)

    # next
    def make_next():
        n = day + 1
        win, line = dialog(root, f"{t.name}: make Day {n}", 420)
        win.grab_set()
        line(f"{t.name.upper()} · DAY {n}", MUTED, True, 9)
        line(title_of(rows[n][2]), TEXT, True, 14)
        line("\nClaude will create the notebook and the notes for this day, with Core and Bonus tasks, "
             "and add function stubs and tests if the day needs them. It doesn't commit anything.")
        line("Takes about 2–5 minutes and uses your Claude usage.", MUTED)
        status = line("", MUTED)
        brow = tk.Frame(win, bg=CARD)
        brow.pack(fill="x", pady=(10, 0))
        cancel = tk.Button(brow, text="Cancel", command=win.destroy, padx=10)
        cancel.pack(side="right", padx=(6, 0))

        def finished(out):
            made = list((t.root / "notebooks").glob(f"day{t.dd(n)}_*.ipynb"))
            if made:
                status.config(text=f"✓ Day {n} is ready: {made[0].name}\n\n{out[-400:]}", fg=GREEN)
                cancel.config(text=f"Open Day {n}", command=lambda: (reload.update(again=True), root.destroy()))
                go.config(state="disabled")
            else:
                status.config(text="✗ Something went wrong:\n" + out[-400:], fg=RED)
                cancel.config(text="Close")
                go.config(text="Try again")

        go = tk.Button(brow, text=f"Create Day {n}", padx=14, bg=GREEN, fg="white", disabledforeground="#cdebd3",
                       command=lambda: claude_task(win, status, [go, cancel], t,
                                                   t.next_prompt.format(n=n, prev=day),
                                                   f"Claude is writing Day {n}", finished))
        go.pack(side="right")

    if day + 1 in rows:
        nxt = card(body, f"NEXT · DAY {day + 1}")
        nrow = tk.Frame(nxt, bg=CARD)
        nrow.pack(fill="x")
        tk.Label(nrow, text=title_of(rows[day + 1][2]), bg=CARD, fg=TEXT, font=(FONT, 10),
                 wraplength=px(260), justify="left").pack(side="left")
        day_dirty = t.git("status", "--short", "--", f"notebooks/day{t.dd(day)}_*", f"notes/day{t.dd(day)}.md")
        day_committed = committed or commit_msg in t.git("log", "--format=%s").splitlines()
        ready = (day_committed and not day_dirty and nbr is not None and not nbr["empty"]
                 and not nbr["errors"] and nbr["answered"] and nb_blanks == 0)
        if ready:
            tk.Button(nrow, text=f"Make Day {day + 1}  ▶", command=make_next, bg=GREEN, fg="white",
                      relief="flat", padx=12, pady=2, font=(FONT, 9, "bold")).pack(side="right")
        else:
            tk.Label(nrow, text=f"unlocks when Day {day} is done\nand committed", bg=CARD, fg=MUTED,
                     font=(FONT, 8), justify="right").pack(side="right")

    # check and commit
    checking = {}

    def check_and_commit():
        """Run the tests in the background (they can take 30+ s), then show the report."""
        if checking:
            return
        checking["on"] = True
        root.config(cursor="watch")
        root.title("Study Hub: running tests…")

        def work():
            try:
                checking["tests"] = t.run(str(t.python), "-m", "pytest", "-q", "-p", "no:cacheprovider")
            except OSError as e:
                checking["tests"] = subprocess.CompletedProcess([], 1, "", str(e))

        def wait():
            if "tests" not in checking:
                root.after(200, wait)
                return
            tests = checking["tests"]
            checking.clear()
            root.config(cursor="")
            root.title("Study Hub")
            report(tests)

        threading.Thread(target=work, daemon=True).start()
        wait()

    def report(tests):
        files = t.git("status", "--short").splitlines()
        nb = t.notebook_report(day) or {"empty": ["notebook not created"], "errors": [], "answered": False}
        notes = t.note_blank_list(day)
        notes = ["notes file not created"] if notes is None else notes

        win, line = dialog(root, f"{t.name}: Day {day} report")
        win.grab_set()

        def check(ok, good, problems):
            if ok:
                line("   ✓  " + good, GREEN)
            for p in problems:
                line("   !  " + p, RED)

        line("TESTS", MUTED, True)
        out = (tests.stdout or "").strip().splitlines() or [(tests.stderr or "").strip() or "no output"]
        failed = [l.split(" - ")[0].split("::")[-1] for l in out if l.startswith(("FAILED", "ERROR"))]
        check(tests.returncode == 0, out[-1],
              [out[-1]] + [f"   {x}" for x in failed[:5]] if tests.returncode != 0 else [])

        line("\nNOTEBOOK", MUTED, True)
        problems = ([f"Empty: {', '.join(nb['empty'])}"] if nb["empty"] else []) + \
                   ([f"Saved an error: {', '.join(nb['errors'])} (fix it, then Run All)"] if nb["errors"] else []) + \
                   ([] if nb["answered"] else ["'Check yourself' not answered (add a Markdown cell)"])
        check(not problems, "Every task done", problems)

        short = [q.replace("`", "") for q in notes]
        short = [q if len(q) <= 45 else q[:44] + "…" for q in short]
        line(f"\nNOTES  (notes/day{t.dd(day)}.md)" + (f": {len(notes)} unanswered" if notes else ""), MUTED, True)
        check(not notes, "Every question answered", short[:6] + ([f"… {len(notes) - 6} more"] if len(notes) > 6 else []))

        line(f"\nFILES TO COMMIT ({len(files)})", MUTED, True)
        for f in files[:8]:
            line("   " + f, MUTED)
        if len(files) > 8:
            line(f"   … and {len(files) - 8} more", MUTED)

        finished = not problems and not notes
        if tests.returncode != 0:
            verdict, color, can_commit = "✗  Tests are failing. Fix them before committing.", RED, False
        elif not files:
            verdict, color, can_commit = "Nothing to commit. Save your files first (Ctrl+K S).", MUTED, False
        elif finished:
            verdict, color, can_commit = f"✓  Day {day} is complete. Ready to commit!", GREEN, True
            readme = (t.root / "README.md").read_text(encoding="utf-8").splitlines()
            if not any(l.startswith(f"| {t.dd(day)} |") for l in readme):
                verdict += f"\n    (Day {day} will be added to the README progress table.)"
        else:
            verdict, color, can_commit = "◐  Tests pass, but the day isn't finished. You can commit it as WIP.", AMBER, True
        line("")
        line(verdict, color, True, 11)
        default = commit_msg if finished else f"wip: day {t.dd(day)} {title_of(commit_msg).lower()}"

        todo = ([f"Failing tests: {', '.join(failed) or out[-1]}"] if tests.returncode != 0 else []) + \
               [f"Notebook: {p}" for p in problems] + [f'Unanswered in notes: "{q}"' for q in notes]

        def fix():
            fwin, fline = dialog(root, f"{t.name}: fix Day {day}", 420)
            fwin.grab_set()
            fline("CLAUDE WILL FIX", MUTED, True, 9)
            for x in todo[:8]:
                fline("   •  " + x.replace("`", ""))
            if len(todo) > 8:
                fline(f"   … and {len(todo) - 8} more")
            fline("\nBonus tasks are left alone. Nothing is committed: you check the result first.", MUTED)
            fline("Takes about 2–5 minutes and uses your Claude usage.", MUTED)
            status = fline("", MUTED)
            frow = tk.Frame(fwin, bg=CARD)
            frow.pack(fill="x", pady=(10, 0))
            fcancel = tk.Button(frow, text="Cancel", command=fwin.destroy, padx=10)
            fcancel.pack(side="right", padx=(6, 0))

            def fixed(output):
                status.config(text="✓ Done. Read what changed before you commit.\n"
                                   "In VS Code: File: Revert File on the notebook, then Restart and Run All.\n\n"
                                   + output[-400:], fg=GREEN)
                fgo.config(state="disabled")
                fcancel.config(text="Show new report", command=lambda: (fwin.destroy(), win.destroy(),
                                                                       check_and_commit()))

            fgo = tk.Button(frow, text="Fix it", padx=14, bg=AMBER, fg="white", disabledforeground="#e8dcc0",
                            command=lambda: claude_task(fwin, status, [fgo, fcancel], t,
                                                        t.fix_prompt.format(day=day, todo="\n".join(
                                                            "- " + x for x in todo)),
                                                        f"Claude is fixing Day {day}", fixed))
            fgo.pack(side="right")

        if not can_commit:
            brow = tk.Frame(win, bg=CARD)
            brow.pack(fill="x", pady=(10, 0))
            tk.Button(brow, text="Close", command=win.destroy, padx=10).pack(side="right", padx=(6, 0))
            if todo:
                tk.Button(brow, text="Fix", command=fix, padx=14, bg=AMBER, fg="white").pack(side="right")
            return

        line("\nCOMMIT MESSAGE", MUTED, True)
        msg = tk.Entry(win, width=48, font=(FONT, 10))
        msg.insert(0, default)
        msg.pack(fill="x", pady=4)
        result = tk.Label(win, text="", bg=CARD, font=(FONT, 10, "bold"), anchor="w", justify="left")
        result.pack(fill="x")
        brow = tk.Frame(win, bg=CARD)
        brow.pack(fill="x", pady=(8, 0))

        def done():
            reload["again"] = True
            root.destroy()

        def do_commit():
            go.config(state="disabled")
            if finished:
                t.add_readme_row(day, title_of(commit_msg))
            t.run("git", "add", "-A")
            c = t.run("git", "commit", "-m", msg.get().strip() or default)
            if c.returncode != 0:
                result.config(text="Commit failed:\n" + (c.stderr or c.stdout).strip()[:300], fg=RED)
                go.config(state="normal")
                return
            result.config(text="✓ Committed. Pushing to GitHub…", fg=GREEN)
            pushed = {}

            def push():
                try:
                    pushed["ok"] = t.run("git", "push", timeout=60).returncode == 0
                except subprocess.TimeoutExpired:
                    pushed["ok"] = False

            def wait():
                if "ok" not in pushed:
                    win.after(300, wait)
                    return
                result.config(text="✓ Committed and pushed. Your square is green!" if pushed["ok"] else
                              "✓ Committed (it counts for today).\n! Push failed. Run 'git push' later.",
                              fg=GREEN if pushed["ok"] else RED)
                cancel.config(text="Done", command=done)

            threading.Thread(target=push, daemon=True).start()
            wait()

        cancel = tk.Button(brow, text="Cancel", command=win.destroy, padx=10)
        cancel.pack(side="right", padx=(6, 0))
        go = tk.Button(brow, text="Commit", command=do_commit, padx=14, bg=GREEN, fg="white")
        go.pack(side="right")
        if todo:
            tk.Button(brow, text="Fix", command=fix, padx=14, bg=AMBER, fg="white").pack(side="left")

    return check_and_commit, committed


def show(tracks, start_key, lock, week=False):
    global S
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled screens
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MinhHieu.StudyHub")  # own taskbar icon
    except (AttributeError, OSError):
        pass
    today = dt.date.today()
    reload = {"again": False, "key": start_key}

    root = tk.Tk()
    S = root.winfo_fpixels("1i") / 96
    root.title("Study Hub")
    root.configure(bg=BG)
    root.attributes("-topmost", True)
    root.resizable(False, False)
    set_icon(root)

    tabs = tk.Frame(root, bg=BG, padx=14, pady=10)
    tabs.pack(fill="x")
    body = tk.Frame(root, bg=BG)
    body.pack(fill="x")
    btns = tk.Frame(root, bg=BG, pady=10)
    btns.pack(fill="x", padx=14, side="bottom")
    current = {"check": None, "track": None}
    tab_buttons = {}

    def place():
        root.update_idletasks()
        w, h = px(500), root.winfo_reqheight()
        root.geometry(f"{w}x{h}+{root.winfo_screenwidth() - w - px(24)}+{px(40)}")

    def select(t):
        for w in body.winfo_children():
            w.destroy()
        reload["key"] = t.key
        current["track"] = t
        current["check"], _ = build_track(root, body, t, reload)
        for k, b in tab_buttons.items():
            on = k == t.key
            b.config(bg=CARD if on else BG, fg=TEXT if on else MUTED,
                     font=(FONT, 10, "bold" if on else "normal"), relief="solid" if on else "flat")
        place()

    for t in tracks:
        done = today.isoformat() in t.commit_dates()
        b = tk.Button(tabs, text=f"{'✓' if done else '●'}  {t.name}  ·  Day {t.current_day()}",
                      command=lambda tr=t: select(tr), padx=10, pady=4, bd=1, cursor="hand2",
                      activebackground=CARD, highlightthickness=0)
        b.pack(side="left", padx=(0, 6))
        tab_buttons[t.key] = b

    def snooze():
        root.withdraw()
        root.after(30 * 60 * 1000, root.deiconify)

    for text, cmd in [("Close", root.destroy), ("Snooze", snooze),
                      ("Week", lambda: week_window(root, tracks)),
                      ("Open VS Code", lambda: subprocess.Popen(f'code "{current["track"].root}"', shell=True)),
                      ("✓ Check", lambda: current["check"]())]:
        tk.Button(btns, text=text, command=cmd, relief="flat", bg=CARD, fg=TEXT, padx=10, pady=3,
                  font=(FONT, 9), highlightbackground=LINE).pack(side="right", padx=(6, 0))

    select(next((t for t in tracks if t.key == start_key), tracks[0]))
    root.bell()
    state = tracks[0].load_state()
    if week or (today.weekday() == 6 and state.get("hub_week_shown") != today.isoformat()):
        state["hub_week_shown"] = today.isoformat()  # auto-show once every Sunday
        tracks[0].save_state(state)
        root.after(300, lambda: week_window(root, tracks))

    def listen():
        """Opening the app again brings this window back, even when it is snoozed."""
        try:
            lock.accept()[0].close()
            root.deiconify()
            root.lift()
        except BlockingIOError:
            pass
        timer["id"] = root.after(300, listen)

    timer = {}
    listen()
    root.bind("<Destroy>", lambda e: root.after_cancel(timer["id"]) if e.widget is root else None)
    root.mainloop()
    return reload


def main():
    tracks = make_tracks()
    if not tracks:
        sys.exit("No study repos found.")
    today = dt.date.today().isoformat()
    pending = [t for t in tracks if today not in t.commit_dates()]
    if "--check" in sys.argv and not pending:
        sys.exit(0)
    lock = socket.socket()
    try:
        lock.bind(("127.0.0.1", 47614))  # only one window at a time
    except OSError:
        if "--check" not in sys.argv:  # ask the running window to come back
            socket.create_connection(("127.0.0.1", 47614), timeout=2).close()
        sys.exit(0)
    lock.listen()
    lock.setblocking(False)
    week, key = "--week" in sys.argv, (pending or tracks)[0].key
    if "--track" in sys.argv[:-1]:
        key = sys.argv[sys.argv.index("--track") + 1]
    while True:
        r = show(tracks, key, lock, week)
        if not r["again"]:
            break
        week, key = False, r["key"]  # reopen with fresh status after a commit


if __name__ == "__main__":
    main()
