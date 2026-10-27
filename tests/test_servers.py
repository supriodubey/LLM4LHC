"""Tests of src/utils/servers.py: detection, precedence, path files, shell lines, the job script's guard, and this
machine's server files (config/servers/*.ini, which stay out of git; those tests skip without them).

Standard library only, from any folder:

    python3 tests/test_servers.py
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "src", "utils"))
import servers  # noqa: E402


class FakeServers(unittest.TestCase):
    """Server files in a temporary folder, markers as temporary folders."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.dir = os.path.join(self.tmp, "servers")
        os.makedirs(self.dir)
        self.marker_a = os.path.join(self.tmp, "marker_a")
        self.marker_b = os.path.join(self.tmp, "marker_b")
        os.makedirs(self.marker_a)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write(self, name, hostnames, marker, extra_paths="", env="", python="kind = prefix\nprefix = ${base}/py"):
        text = textwrap.dedent("""\
            [detect]
            hostnames = {hostnames}
            markers = {marker}
            [paths]
            base = {base}
            runs = ${{base}}/runs
            models = ${{base}}/models
            madgraph_default_store = ${{base}}/store
            {extra_paths}
            [python]
            {python}
            [slurm]
            options = --partition=test
            [env]
            {env}
            """).format(hostnames=hostnames, marker=marker, base=os.path.join(self.tmp, name),
                        extra_paths=extra_paths, python=python, env=env)
        path = os.path.join(self.dir, name + ".ini")
        with open(path, "w") as f:
            f.write(text)
        return path


class TestDetection(FakeServers):
    def test_exactly_one_server_fits(self):
        self.write("a", "hosta|hostb", self.marker_a)
        self.write("b", "hostc", self.marker_b)                 # its marker does not exist
        server, reason = servers.current(environ={}, host="hosta", servers_dir=self.dir)
        self.assertEqual(server.name, "a")
        self.assertIn("matches", reason)

    def test_host_alone_is_not_enough(self):
        self.write("a", "hosta", self.marker_b)                 # host fits, marker missing
        with self.assertRaises(servers.ServerError) as e:
            servers.current(environ={}, host="hosta", servers_dir=self.dir)
        self.assertIn("no server fits", str(e.exception))

    def test_marker_alone_is_not_enough(self):
        self.write("a", "hosta", self.marker_a)
        with self.assertRaises(servers.ServerError):
            servers.current(environ={}, host="elsewhere", servers_dir=self.dir)

    def test_two_fitting_servers_stop(self):
        self.write("a", "hosta", self.marker_a)
        self.write("b", "host.*", self.marker_a)
        with self.assertRaises(servers.ServerError) as e:
            servers.current(environ={}, host="hosta", servers_dir=self.dir)
        self.assertIn("2 servers fit", str(e.exception))
        server, _ = servers.current(environ={"JETLLM_SERVER": "b"}, host="hosta", servers_dir=self.dir)
        self.assertEqual(server.name, "b")

    def test_explicit_server_needs_its_markers(self):
        self.write("a", "hosta", self.marker_a)
        self.write("b", "hostb", self.marker_b)
        with self.assertRaises(servers.ServerError) as e:
            servers.current(environ={"JETLLM_SERVER": "b"}, host="hosta", servers_dir=self.dir)
        self.assertIn("marker folders are missing", str(e.exception))

    def test_explicit_server_on_an_unlisted_host_warns(self):
        self.write("a", "hosta", self.marker_a)
        server, reason = servers.current(environ={"JETLLM_SERVER": "a"}, host="newnode", servers_dir=self.dir)
        self.assertEqual(server.name, "a")
        self.assertIn("WARNING", reason)

    def test_unknown_explicit_server(self):
        self.write("a", "hosta", self.marker_a)
        with self.assertRaises(servers.ServerError) as e:
            servers.current(environ={"JETLLM_SERVER": "nope"}, host="hosta", servers_dir=self.dir)
        self.assertIn("no config/servers/nope.ini", str(e.exception))


class TestServerFile(FakeServers):
    def test_keys_expand_in_order(self):
        path = self.write("a", "hosta", self.marker_a, extra_paths="here = ${repo}/x")
        server = servers.Server(path)
        self.assertEqual(server.paths["runs"], os.path.join(self.tmp, "a", "runs"))
        self.assertEqual(server.paths["here"], os.path.join(servers.REPO, "x"))

    def test_bad_files_stop(self):
        bad = {"unknown key": dict(extra_paths="x = ${nothere}/y"),
               "relative path": dict(extra_paths="x = relative/path"),
               "capital path key": dict(extra_paths="X = /abs"),
               "unsafe env value": dict(env="A = $(rm -rf /)"),
               "lower-case env name": dict(env="a = 1"),
               "unknown python kind": dict(python="kind = venv")}
        for label, kwargs in bad.items():
            with self.subTest(label):
                path = self.write("a", "hosta", self.marker_a, **kwargs)
                with self.assertRaises(servers.ServerError):
                    servers.Server(path).python_setup()
        with self.assertRaises(servers.ServerError):
            servers.Server(self.write("a", "host(", self.marker_a))       # not a regular expression

    def test_env_keeps_shell_variables(self):
        path = self.write("a", "hosta", self.marker_a, env="C = ${runs}/c/${SLURM_JOB_PARTITION:-default}")
        self.assertEqual(servers.Server(path).env["C"],
                         os.path.join(self.tmp, "a", "runs") + "/c/${SLURM_JOB_PARTITION:-default}")

    def test_comment_after_a_value(self):
        path = self.write("a", "hosta", self.marker_a, env="HF_HUB_OFFLINE = 1   # no internet on the nodes")
        self.assertEqual(servers.Server(path).env["HF_HUB_OFFLINE"], "1")

    def test_generation_config(self):
        path = self.write("a", "hosta", self.marker_a)
        with self.assertRaises(servers.ServerError) as e:
            servers.generation_config(servers.Server(path))
        self.assertIn("no [generation] section", str(e.exception))
        section = ("[generation]\nmg5_dir = ${base}/mg5\ndiagram_tools = /usr\nscheduler = slurm\n"
                   "python_venv = /venvs/madtools_{arch}  # one per CPU type\narch_list = milan genoa\n")
        with open(path, "a") as f:
            f.write(section)
        text = servers.generation_config(servers.Server(path))
        self.assertIn(f"MG5_DIR={os.path.join(self.tmp, 'a', 'mg5')}", text)
        self.assertIn(f"LLM4LHC_DIR={servers.REPO}", text)
        self.assertIn(f"STORED_DIR={os.path.join(self.tmp, 'a', 'store', 'processes')}", text)
        self.assertIn("LOADER_PYTHON=''", text)
        if shutil.which("bash"):
            out = subprocess.run(["bash", "-c", text + '\nprintf "%s|" "$PYTHON_VENV" "$ARCH_LIST" "$ACCOUNT"'],
                                 stdout=subprocess.PIPE, universal_newlines=True).stdout
            self.assertEqual(out, "/venvs/madtools_{arch}|milan genoa||")
        for old, new in (("scheduler = slurm", "scheduler = cron"), ("arch_list", "nonsense = 1\narch_list"),
                         ("diagram_tools = /usr", "diagram_tools = $HOME/tools"),
                         ("python_venv = /venvs", "python_venv = ~/venvs")):
            with self.subTest(new):
                path = self.write("a", "hosta", self.marker_a)
                with open(path, "a") as f:
                    f.write(section.replace(old, new))
                with self.assertRaises(servers.ServerError) as e:
                    servers.generation_config(servers.Server(path))
                self.assertIn(new.split()[0], str(e.exception))

    def test_missing_key_is_a_clear_message(self):
        path = self.write("a", "hosta", self.marker_a)
        with open(path) as f:
            text = f.read()
        with open(path, "w") as f:
            f.write(text.replace("hostnames = hosta\n", ""))
        with self.assertRaises(servers.ServerError) as e:
            servers.Server(path)
        self.assertIn("no [detect] hostnames", str(e.exception))


class TestCheckAndShell(FakeServers):
    def setUp(self):
        super().setUp()
        self.server = servers.Server(self.write("a", "hosta", self.marker_a, env="FOO = ${runs}/foo-$USER"))

    def test_stale_path_variable_is_a_problem(self):
        problems = servers.check(self.server, environ={"JETLLM_RUNS": "/somewhere/else"})
        self.assertTrue(any("JETLLM_RUNS=/somewhere/else" in p for p in problems))
        same = {"JETLLM_RUNS": self.server.paths["runs"] + "/"}
        self.assertFalse(servers.check(self.server, environ=same))

    def test_training_inputs_must_exist(self):
        problems = "\n".join(servers.check(self.server, train=True, environ={}))
        for missing in ("runs", "models", "py/bin/python"):
            self.assertIn(missing, problems)
        os.makedirs(self.server.paths["runs"])
        os.makedirs(self.server.paths["models"])
        os.makedirs(os.path.join(self.tmp, "a", "py", "bin"))
        open(os.path.join(self.tmp, "a", "py", "bin", "python"), "w").close()
        problems = "\n".join(servers.check(self.server, train=True, environ={}))
        self.assertNotIn("missing folder", problems)
        if os.path.realpath(os.path.join(servers.REPO, "models")) != os.path.realpath(self.server.paths["models"]):
            self.assertIn("ln -s", problems)                  # the configs read <checkout>/models

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_shell_lines_evaluate(self):
        class OneView:                                        # stands in for a Dataset
            spec, file = "d:v", "dataset.ini"

            @staticmethod
            def overrides(server):
                return ["data.amplitude_dir=/x y", "data.parton_dir=/p"]
        lines = servers.shell(self.server, OneView(), environ={})
        script = lines + '\nprintf "%s|" "$JETLLM_SERVER" "$JETLLM_RUNS" "$FOO" "$JETLLM_PYTHON" ' \
                         '"${JETLLM_DATA_OVERRIDES[@]}"'
        out = subprocess.run(["bash", "-c", script], stdout=subprocess.PIPE, universal_newlines=True,
                             env=dict(os.environ, USER="tester")).stdout
        runs = self.server.paths["runs"]
        self.assertEqual(out.split("|")[:6], ["a", runs, runs + "/foo-tester", os.path.join(self.tmp, "a", "py",
                                              "bin", "python"), "data.amplitude_dir=/x y", "data.parton_dir=/p"])

    def test_shell_refuses_a_stale_variable(self):
        with self.assertRaises(servers.ServerError):
            servers.shell(self.server, None, environ={"JETLLM_ROOT": "/old/copy"})


class TestRealFiles(unittest.TestCase):
    """The data/amplitude/*/dataset.ini of this checkout, and this machine's config/servers/*.ini if it has them."""

    def setUp(self):
        try:
            self.servers = servers.load_servers()
        except (servers.ServerError, OSError):
            self.servers = []

    def test_server_files_are_told_apart(self):
        if not self.servers:
            self.skipTest("no server files on this machine")
        markers = [m for s in self.servers for m in s.markers]
        self.assertEqual(len(markers), len(set(markers)))
        host = servers.short_hostname()
        self.assertLessEqual(sum(s.fits(host)[0] and not s.fits(host)[1] for s in self.servers), 1)

    def test_datasets(self):
        specs = servers.all_dataset_specs()
        self.assertEqual(specs, ["complete_lo:diagrams", "complete_lo:standards", "madgraph_default:store"])
        for spec in specs:
            dataset = servers.Dataset(spec)
            self.assertTrue(os.path.isfile(dataset.split_file))
            self.assertTrue(os.path.isfile(os.path.join(dataset.parton_dir, "metadata", "processes.json")))

    def test_every_local_server_holds_every_dataset_view(self):
        if not self.servers:
            self.skipTest("no server files on this machine")
        for server in self.servers:
            for spec in servers.all_dataset_specs():
                with self.subTest(server=server.name, dataset=spec):
                    dataset = servers.Dataset(spec)
                    self.assertTrue(os.path.isabs(dataset.amplitude_dir(server)))
                    overrides = dataset.overrides(server)
                    self.assertEqual([o.split("=")[0] for o in overrides],
                                     ["data.amplitude_dir", "data.amplitude_file", "data.parton_dir",
                                      "data.exclude_from_training_file", "data.max_events_per_process"])
                    self.assertEqual(overrides[-1], "data.max_events_per_process=120000")
                    self.assertTrue(os.path.isfile(dataset.split_file))
                    self.assertTrue(os.path.isfile(os.path.join(dataset.parton_dir, "metadata", "processes.json")))

    def test_dataset_names(self):
        self.assertEqual(servers.Dataset("madgraph_default").view, "store")
        for spec in ("complete_lo", "complete_lo:nope", "nope"):
            with self.subTest(spec), self.assertRaises(servers.ServerError):
                servers.Dataset(spec)

    def test_this_machine(self):
        host = servers.short_hostname()
        fitting = [s for s in self.servers if s.fits(host)[0] and not s.fits(host)[1]]
        if not fitting:
            self.skipTest("not on a known server")
        self.assertEqual(servers.current(environ={})[0].name, fitting[0].name)


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class TestJobScript(unittest.TestCase):
    """run_scripts/amplitude/train.slurm stops before any server step when an override would change the dataset."""

    def run_job(self, *overrides, **env):
        return subprocess.run(["bash", os.path.join(REPO, "run_scripts", "amplitude", "train.slurm"),
                               "madgraph_default", "some_config"] + list(overrides),
                              cwd=tempfile.gettempdir(), env=dict(os.environ, **env),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)

    def test_dataset_overrides_are_refused(self):
        for override in ("data.amplitude_dir=/x", "+data.parton_dir=/x", "++data.max_events_per_process=5",
                         "data={amplitude_dir:/x}", "+data={parton_dir:/x}", "~data.exclude_from_training_file",
                         "~data", "data.amplitude_file=other.npy"):
            with self.subTest(override):
                result = self.run_job(override)
                self.assertEqual(result.returncode, 1)
                self.assertIn("come from the first argument", result.stdout)

    def test_own_checkout_inside_an_allocation(self):
        # under salloc / srun SLURM_JOB_ID is set, and the working directory is not the checkout
        result = self.run_job("data.parton_dir=/x", SLURM_JOB_ID="7")
        self.assertNotIn("is not the checkout", result.stdout)
        self.assertIn("come from the first argument", result.stdout)


if __name__ == "__main__":
    unittest.main()
