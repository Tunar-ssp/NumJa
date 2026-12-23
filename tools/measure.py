"""Runs the tests, the MNIST training and the speed comparison.

Usage: python tools/measure.py            everything
       python tools/measure.py benchmark  only the speed comparison

Needs a JDK (17 or newer), git, and Python with NumPy. Writes build/results.md
"""
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OLD_VERSION = "8b2eccf"  # the last commit before the rewrite
# Some machines limit NumPy to one core with these. NumJa uses all cores, so NumPy should too.
for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_CORETYPE", "OPENBLAS_L2_SIZE"]:
    os.environ.pop(name, None)

VECTOR = ["--add-modules", "jdk.incubator.vector"]
# Set the variable GRADLE to use an installed Gradle instead of the wrapper.
GRADLE = os.environ.get("GRADLE", os.path.join(ROOT, "gradlew.bat" if os.name == "nt" else "gradlew")).split("|")


def run(*command):
    print(">", " ".join(command[:6]), flush=True)
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        sys.exit(result.stdout + result.stderr)
    return result.stdout


def gradle(*tasks):
    return run(*GRADLE, "--console=plain", "-q", *tasks)


def path(*parts):
    return os.path.join(ROOT, *parts)


def classpath(*folders):
    return os.pathsep.join(folders)


def times(output):
    """Reads lines such as "matmul float64 128 <tab> 0.123"."""
    return dict(line.split("\t") for line in output.splitlines() if "\t" in line)


def build_old_version():
    """Takes the old source code out of git and compiles it."""
    source, classes = path("build", "old", "source"), path("build", "old", "classes")
    files = []
    for name in run("git", "ls-tree", "-r", "--name-only", OLD_VERSION, "NumJa").split():
        file = os.path.join(source, *name.split("/"))
        os.makedirs(os.path.dirname(file), exist_ok=True)
        with open(file, "w", encoding="utf-8") as f:
            f.write(run("git", "show", f"{OLD_VERSION}:{name}"))
        files.append(file)
    benchmarks = [path("benchmarks", "Bench.java"), path("benchmarks", "BenchOld.java")]
    run("javac", "-encoding", "UTF-8", "-d", classes, *files, *benchmarks)
    return classes


def benchmark():
    old = build_old_version()
    gradle("classes", "vectorClasses")
    library, vector, new = path("build/classes/java/main"), path("build/classes/java/vector"), path("build/benchmarks")
    run("javac", "-cp", library, "-d", new, path("benchmarks", "Bench.java"), path("benchmarks", "BenchNew.java"))

    columns = {
        "Old NumJa": times(run("java", "-cp", old, "BenchOld")),
        "New NumJa": times(run("java", "-cp", classpath(library, new), "BenchNew")),
        "New NumJa, Vector API": times(run("java", *VECTOR, "-cp", classpath(library, vector, new), "BenchNew")),
        "NumPy": times(run(sys.executable, path("benchmarks", "bench_numpy.py"))),
    }
    lines = ["## Speed", "", "Median time in milliseconds, lower is better. A dash means that the old version cannot do it.", "",
             "| | " + " | ".join(columns) + " |", "|---" + "|---:" * len(columns) + "|"]
    for name in columns["NumPy"]:
        cells = [f"{float(c[name]):.3g}" if name in c else "-" for c in columns.values()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def tests():
    gradle("cleanTest", "cleanVectorTest", "test", "vectorTest")
    lines = ["## Tests", ""]
    for task, title in [("test", "Plain Java"), ("vectorTest", "With the Vector API")]:
        total = failed = 0
        folder = path("build", "test-results", task)
        for name in os.listdir(folder):
            if name.endswith(".xml"):
                suite = ET.parse(os.path.join(folder, name)).getroot()
                total += int(suite.get("tests"))
                failed += int(suite.get("failures")) + int(suite.get("errors"))
        lines.append(f"- {title}: {total} tests, {failed} failed")
    return lines


def training():
    return ["## MNIST", "", "```", gradle("trainMnist").strip(), "```", "", "```", gradle("evaluateMnist").strip(), "```"]


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":")[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def machine():
    java = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
    java = next(line for line in java.splitlines() if " version " in line)
    return ["## Machine", "", f"- CPU: {cpu_name()}, {os.cpu_count()} logical cores", f"- System: {platform.system()} {platform.release()}",
            f"- Java: {java}", f"- Python {platform.python_version()}, NumPy {np.__version__}"]


if __name__ == "__main__":
    report = machine()
    if sys.argv[1:] != ["benchmark"]:
        report += [""] + tests() + [""] + training()
    report += [""] + benchmark()
    os.makedirs(path("build"), exist_ok=True)
    with open(path("build", "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
