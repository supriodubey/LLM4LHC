"""The servers the project runs on, and where each keeps its files.

One file per server, config/servers/<name>.ini, holds everything that differs between servers: the data and output
folders, the Python setup, the sbatch options and the job environment (config/servers/README.md). The code, the
configs and the meaning of the datasets are the same everywhere. The repository root is the checkout that holds this
file, found at run time, so a checkout works from any working directory and at any absolute path.

Which server, in this order:
  1. JETLLM_SERVER=<name> chooses it. Its marker folders must exist; a host outside its host names only warns.
  2. Otherwise detection: the one server whose host names match this host AND whose marker folders all exist.
  3. Anything else (no server, or several) stops with a message that names the fix.
JETLLM_ROOT, JETLLM_DATA, JETLLM_AMPLITUDES and JETLLM_RUNS already set in the shell must equal the chosen server's
values, else `check` and `shell` stop instead of mixing two servers.

Command line (python3 >= 3.6, standard library only, so it runs before the project's Python is set up):
  python3 src/utils/servers.py which                   the server and why
  python3 src/utils/servers.py paths                   its folders and the JETLLM_* path variables
  python3 src/utils/servers.py check [--train] [--dataset D ...]
                                                       inputs that must exist (exit status 1 on a problem)
  python3 src/utils/servers.py shell --dataset D       bash lines for run_scripts/amplitude/train.slurm
  python3 src/utils/servers.py sbatch-options          this server's sbatch options
  python3 src/utils/servers.py generation-config       the Complete-LO generator's settings (its config.sh)
D is a dataset of data/amplitude/ and, if it has several views, the view: madgraph_default, complete_lo:standards,
complete_lo:diagrams.
"""

import argparse
import configparser
import os
import re
import shlex
import socket
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SERVERS_DIR = os.path.join(REPO, "config", "servers")
DATASETS_DIR = os.path.join(REPO, "data", "amplitude")
KEY = re.compile(r"\$\{([a-z_][a-z0-9_]*)\}")    # ${key}: ${repo} or a [paths] key; $CAPITALS are left to the shell
PATH_KEY = re.compile(r"[a-z_][a-z0-9_]*")
ENV_NAME = re.compile(r"[A-Z_][A-Z0-9_]*")
UNSAFE = re.compile(r"[\"`\\]|\$\(")              # never in an [env] value, which is exported in double quotes


class ServerError(Exception):
    """A server or dataset that cannot be used as asked; the message says what to change."""


def _read(path):
    parser = configparser.ConfigParser(interpolation=None, comment_prefixes=("#", ";"), inline_comment_prefixes=("#",))
    parser.optionxform = str                      # keep capitals: [env] names are environment variables
    try:
        with open(path) as f:
            parser.read_file(f)
    except configparser.Error as e:
        raise ServerError(f"{path}: {e}")
    return parser


def _expand(value, known, where):
    def sub(match):
        if match.group(1) not in known:
            raise ServerError(f"{where}: unknown ${{{match.group(1)}}} (known here: {', '.join(sorted(known))})")
        return known[match.group(1)]
    return KEY.sub(sub, value)


class Server:
    """One config/servers/<name>.ini, with every ${key} expanded."""

    def __init__(self, path):
        self.file = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        parser = _read(path)
        for section, key in (("detect", "hostnames"), ("detect", "markers"), ("paths", None), ("python", "kind")):
            if not parser.has_section(section) or (key and not parser.has_option(section, key)):
                raise ServerError(f"{path}: no [{section}]" + (f" {key}" if key else " section"))
        self.hostnames = parser.get("detect", "hostnames").strip()
        try:
            self.host_pattern = re.compile(self.hostnames)
        except re.error as e:
            raise ServerError(f"{path} [detect] hostnames: not a regular expression ({e})")
        self.markers = parser.get("detect", "markers").split()
        if not self.markers:
            raise ServerError(f"{path} [detect] markers: name at least one folder that exists only on this server")
        known = {"repo": REPO}
        self.paths = {}
        for key, raw in parser.items("paths"):
            where = f"{path} [paths] {key}"
            if not PATH_KEY.fullmatch(key):
                raise ServerError(f"{where}: path keys are lower case")
            value = os.path.normpath(_expand(raw.strip(), known, where))
            if not os.path.isabs(value):
                raise ServerError(f"{where} = {value}: not an absolute path")
            known[key] = self.paths[key] = value
        self.python = {key: _expand(raw.strip(), known, f"{path} [python] {key}")
                       for key, raw in parser.items("python")}
        self.sbatch_options = parser.get("slurm", "options", fallback="").split()
        self.generation = ({key: _expand(raw.strip(), known, f"{path} [generation] {key}")
                            for key, raw in parser.items("generation")} if parser.has_section("generation") else None)
        self.env = {}
        if parser.has_section("env"):
            for name, raw in parser.items("env"):
                value = _expand(raw.strip(), known, f"{path} [env] {name}")
                if not ENV_NAME.fullmatch(name) or UNSAFE.search(value):
                    raise ServerError(f"{path} [env] {name} = {value}: a variable name in capitals and a value "
                                      'without " ` \\ or $( are allowed')
                self.env[name] = value

    def fits(self, host):
        """(host matches the host names, marker folders missing here)."""
        return (self.host_pattern.fullmatch(host) is not None,
                [m for m in self.markers if not os.path.isdir(m)])

    def python_setup(self):
        """Bash lines that put this server's Python first on PATH and set JETLLM_PYTHON to the python they expect."""
        kind = self.python.get("kind")
        if kind == "prefix":
            prefix = self.python["prefix"]
            return [f'export PATH={shlex.quote(os.path.join(prefix, "bin"))}:"$PATH"',
                    f"JETLLM_PYTHON={shlex.quote(os.path.join(prefix, 'bin', 'python'))}"]
        if kind == "conda":
            modules = self.python.get("modules", "").split()
            lines = ["module load " + " ".join(shlex.quote(m) for m in modules)] if modules else []
            return lines + [
                'source "$(conda info --base)/etc/profile.d/conda.sh"',
                "_jetllm_flags=$-; set +u      # conda's (de)activation scripts read unset variables",
                'while [ "${CONDA_SHLVL:-0}" -gt 0 ]; do conda deactivate; done',
                "conda activate " + shlex.quote(self.python["conda_env"]),
                'case $_jetllm_flags in *u*) set -u;; esac',
                'JETLLM_PYTHON="$CONDA_PREFIX/bin/python"']
        raise ServerError(f"{self.file} [python] kind = {kind}: use prefix or conda")


def load_servers(servers_dir=None):
    servers_dir = servers_dir or SERVERS_DIR
    files = sorted(f for f in os.listdir(servers_dir) if f.endswith(".ini"))
    if not files:
        raise ServerError(f"no server files (*.ini) in {servers_dir}")
    return [Server(os.path.join(servers_dir, f)) for f in files]


def short_hostname():
    return socket.gethostname().split(".")[0]


def current(environ=None, host=None, servers_dir=None):
    """(server, reason) for this machine; ServerError when the choice is not certain."""
    environ = os.environ if environ is None else environ
    host = host or short_hostname()
    servers = load_servers(servers_dir)
    chosen = environ.get("JETLLM_SERVER", "").strip()
    if chosen:
        by_name = {s.name: s for s in servers}
        if chosen not in by_name:
            raise ServerError(f"JETLLM_SERVER={chosen}: there is no config/servers/{chosen}.ini "
                              f"(servers: {', '.join(sorted(by_name))})")
        server = by_name[chosen]
        host_ok, missing = server.fits(host)
        if missing:
            raise ServerError(f"JETLLM_SERVER={chosen}, but its marker folders are missing on host {host}: "
                              f"{' '.join(missing)}. This is not {chosen}: unset JETLLM_SERVER or choose another server.")
        reason = f"chosen by JETLLM_SERVER={chosen}, marker folders exist"
        if not host_ok:
            reason += (f"; WARNING: host {host} is not in its host names ({server.hostnames}), "
                       f"add it to {server.file}")
        return server, reason
    fitting, report = [], []
    for server in servers:
        host_ok, missing = server.fits(host)
        if host_ok and not missing:
            fitting.append(server)
        report.append(f"  {server.name}: host names {server.hostnames} {'match' if host_ok else 'do not match'}; "
                      + (f"missing {' '.join(missing)}" if missing else "marker folders exist"))
    if len(fitting) == 1:
        return fitting[0], f"host {host} matches its host names, marker folders exist"
    what = "no server fits" if not fitting else f"{len(fitting)} servers fit ({', '.join(s.name for s in fitting)})"
    raise ServerError(f"{what} host {host}:\n" + "\n".join(report)
                      + "\nSet JETLLM_SERVER=<name>, or add this host to config/servers/<name>.ini "
                        "(config/servers/README.md).")


def path_variables(server):
    """The JETLLM_* path variables the configs read (${oc.env:JETLLM_...}), for this checkout on this server."""
    variables = {"JETLLM_ROOT": REPO, "JETLLM_DATA": os.path.join(REPO, "data")}
    if "madgraph_default_store" in server.paths:
        variables["JETLLM_AMPLITUDES"] = server.paths["madgraph_default_store"]
    if "runs" in server.paths:
        variables["JETLLM_RUNS"] = server.paths["runs"]
    return variables


def conflicts(server, environ=None):
    """JETLLM_* path variables set in the shell to something else than this server's value."""
    environ = os.environ if environ is None else environ
    return [f"  {name}={environ[name]} (server {server.name}: {value})"
            for name, value in path_variables(server).items()
            if environ.get(name) and os.path.normpath(environ[name]) != os.path.normpath(value)]


class Dataset:
    """One view of a dataset: data/amplitude/<name>/dataset.ini (data/amplitude/README.md)."""

    def __init__(self, spec, datasets_dir=None, root=None):
        datasets_dir = datasets_dir or DATASETS_DIR
        self.root = root or REPO                  # dataset.ini paths are relative to it
        name, _, view = spec.partition(":")
        self.file = os.path.join(datasets_dir, name, "dataset.ini")
        if not name or not os.path.isfile(self.file):
            raise ServerError(f"unknown dataset {spec}; datasets: {', '.join(dataset_names(datasets_dir))}")
        self.parser = _read(self.file)
        try:
            views = dict(self.parser.items("views"))
            self.amplitude_file = self.parser.get("dataset", "amplitude_file")
            self.rows_used = self.parser.getint("dataset", "rows_used")
            parton_dir = self.parser.get("registry", "parton_dir")
            split_file = self.parser.get("registry", "exclude_from_training_file")
        except (configparser.Error, ValueError) as e:
            raise ServerError(f"{self.file}: {e}")
        if not view:
            if len(views) != 1:
                raise ServerError(f"dataset {name} has the views {', '.join(sorted(views))}; "
                                  f"name one, e.g. {name}:{sorted(views)[0]}")
            view = next(iter(views))
        if view not in views:
            raise ServerError(f"dataset {name} has no view {view}; views: {', '.join(sorted(views))}")
        self.name, self.view, self.spec = name, view, f"{name}:{view}"
        self.location = views[view].strip()
        self.parton_dir = os.path.join(self.root, parton_dir)
        self.split_file = os.path.join(self.root, split_file)

    def amplitude_dir(self, server):
        """The view's folder on `server` (it holds processes/<folder>/<amplitude_file>)."""
        key, _, sub = self.location.partition("/")
        if key not in server.paths:
            raise ServerError(f"server {server.name} has no copy of {self.name}: {server.file} [paths] has no {key} "
                              f"(needed by {self.file} [views] {self.view})")
        return os.path.join(server.paths[key], sub) if sub else server.paths[key]

    def overrides(self, server):
        """The Hydra overrides that point a run at this view on `server`. The row limit equals `rows_used`, the
        rows every copy holds, because the loader silently reads fewer rows from a shorter copy."""
        return [f"data.amplitude_dir={self.amplitude_dir(server)}",
                f"data.amplitude_file={self.amplitude_file}",
                f"data.parton_dir={self.parton_dir}",
                f"data.exclude_from_training_file={self.split_file}",
                f"data.max_events_per_process={self.rows_used}"]


def dataset_names(datasets_dir=None):
    datasets_dir = datasets_dir or DATASETS_DIR
    return sorted(d for d in os.listdir(datasets_dir) if os.path.isfile(os.path.join(datasets_dir, d, "dataset.ini")))


def all_dataset_specs(datasets_dir=None):
    """Every dataset:view of data/amplitude/."""
    datasets_dir = datasets_dir or DATASETS_DIR
    return [f"{name}:{view}" for name in dataset_names(datasets_dir)
            for view in sorted(_read(os.path.join(datasets_dir, name, "dataset.ini")).options("views"))]


def check(server, datasets=(), train=False, environ=None):
    """Problems (empty list = fine). Inputs must exist; only run folders below `runs` and caches may be created."""
    problems = []
    bad = conflicts(server, environ)
    if bad:
        problems.append(f"set in this shell, but not to server {server.name}'s values (unset them):\n" + "\n".join(bad))

    def need(label, path, kind="dir"):
        if not (os.path.isdir(path) if kind == "dir" else os.path.isfile(path)):
            problems.append(f"{label}: missing {'folder' if kind == 'dir' else 'file'} {path}")

    for dataset in datasets:
        try:
            need(f"{dataset.spec} |M|^2 folders", os.path.join(dataset.amplitude_dir(server), "processes"))
        except ServerError as e:
            problems.append(str(e))
            continue
        need(f"{dataset.spec} process registry", os.path.join(dataset.parton_dir, "metadata", "processes.json"), "file")
        need(f"{dataset.spec} particle registry", os.path.join(dataset.parton_dir, "metadata", "particles.json"), "file")
        need(f"{dataset.spec} held-out list", dataset.split_file, "file")
    if train:
        need("code", os.path.join(REPO, "run.py"), "file")
        for key in ("runs", "models"):
            if key not in server.paths:
                problems.append(f"{server.file} [paths] has no {key}")
        if "runs" in server.paths:
            need("runs (run folders are created below it)", server.paths["runs"])
            if os.path.isdir(server.paths["runs"]) and not os.access(server.paths["runs"], os.W_OK):
                problems.append(f"runs: {server.paths['runs']} is not writable")
        if "models" in server.paths:
            need("models", server.paths["models"])
            here = os.path.join(REPO, "models")
            if os.path.realpath(here) != os.path.realpath(server.paths["models"]):
                problems.append(f"the configs read the models from {here}, this server keeps them in "
                                f"{server.paths['models']}: link them once with  ln -s {server.paths['models']} {here}")
        if server.python.get("kind") == "prefix":
            need("Python", os.path.join(server.python["prefix"], "bin", "python"), "file")
    return problems


def shell(server, dataset, environ=None):
    """Bash lines for a run script: path variables, job environment, Python setup, JETLLM_DATA_OVERRIDES."""
    bad = conflicts(server, environ)
    if bad:
        raise ServerError(f"set in this shell, but not to server {server.name}'s values (unset them):\n"
                          + "\n".join(bad))
    lines = [f"# server {server.name} ({server.file}); dataset {dataset.spec} ({dataset.file})",
             f"export JETLLM_SERVER={shlex.quote(server.name)}"]
    lines += [f"export {name}={shlex.quote(value)}" for name, value in path_variables(server).items()]
    lines += [f'export {name}="{value}"' for name, value in server.env.items()]    # $SLURM_* etc. expand here
    lines += server.python_setup()
    lines.append("JETLLM_DATA_OVERRIDES=(" + " ".join(shlex.quote(o) for o in dataset.overrides(server)) + ")")
    return "\n".join(lines)


GENERATION_KEYS = {   # [generation] key -> config.sh variable of data/amplitude/complete_lo/generation; required keys
    "mg5_dir": ("MG5_DIR", True), "diagram_tools": ("DIAGRAM_TOOLS_ENV", True), "scheduler": ("SCHEDULER", True),
    "modules": ("MODULES", False), "python_venv": ("PYTHON_VENV", False), "arch_list": ("ARCH_LIST", False),
    "partition": ("PARTITION", False), "account": ("ACCOUNT", False), "throttle": ("THROTTLE", False),
    "local_jobs": ("LOCAL_JOBS", False), "local_cores": ("LOCAL_CORES", False)}
GENERATION_PATHS = ("mg5_dir", "diagram_tools", "python_venv")   # absolute: config.sh takes every value literally


def generation_config(server):
    """The settings of the Complete-LO generator on `server`, as the KEY=value lines of its config.sh."""
    if server.generation is None:
        raise ServerError(f"{server.file} has no [generation] section (config/servers/README.md)")
    unknown = sorted(set(server.generation) - set(GENERATION_KEYS))
    missing = sorted(k for k, (_, required) in GENERATION_KEYS.items() if required and not server.generation.get(k))
    if unknown or missing:
        raise ServerError(f"{server.file} [generation]: unknown keys {unknown}, missing keys {missing}")
    if server.generation["scheduler"] not in ("slurm", "local"):
        raise ServerError(f"{server.file} [generation] scheduler = {server.generation['scheduler']}: use slurm or local")
    for key in GENERATION_PATHS:
        value = server.generation.get(key, "")
        if value and not os.path.isabs(value):
            raise ServerError(f"{server.file} [generation] {key} = {value}: an absolute path is needed "
                              "($HOME or ~ are not expanded)")
    values = {var: server.generation.get(key, "") for key, (var, _) in GENERATION_KEYS.items()}
    values["LLM4LHC_DIR"] = REPO
    values["LOADER_PYTHON"] = ""   # off: stage validate's loader dry run needs the amplitude training code
    if "madgraph_default_store" in server.paths:
        values["STORED_DIR"] = os.path.join(server.paths["madgraph_default_store"], "processes")
    return "\n".join(f"{var}={shlex.quote(value)}" for var, value in values.items())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("which", help="the server and why")
    commands.add_parser("paths", help="its folders and the JETLLM_* path variables")
    p = commands.add_parser("check", help="inputs that must exist (exit status 1 on a problem)")
    p.add_argument("--train", action="store_true", help="also code, runs, models and Python (a training job)")
    p.add_argument("--dataset", action="append", default=[], help="dataset[:view] of data/amplitude/")
    p = commands.add_parser("shell", help="bash lines for run scripts")
    p.add_argument("--dataset", required=True, help="dataset[:view] of data/amplitude/")
    commands.add_parser("sbatch-options", help="this server's sbatch options")
    commands.add_parser("generation-config", help="the Complete-LO generator's settings (KEY=value lines)")
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    try:
        server, reason = current()
        if "WARNING" in reason:
            print(f"servers.py: {reason}", file=sys.stderr)
        if args.command == "which":
            print(f"{server.name}: {reason} ({server.file})")
        elif args.command == "paths":
            for key, value in list(server.paths.items()) + list(path_variables(server).items()):
                print(f"{key:24s} {value}")
        elif args.command == "check":
            problems = check(server, [Dataset(d) for d in args.dataset], args.train)
            for problem in problems:
                print(f"!! {problem}", file=sys.stderr)
            if problems:
                return 1
            print(f"server {server.name}: inputs present ({reason})")
        elif args.command == "shell":
            print(shell(server, Dataset(args.dataset)))
        elif args.command == "sbatch-options":
            print(" ".join(server.sbatch_options))       # for  opts=$(...) && sbatch $opts ...
        elif args.command == "generation-config":
            print(generation_config(server))
    except ServerError as e:
        print(f"servers.py: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
