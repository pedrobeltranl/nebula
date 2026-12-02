#!/usr/bin/env python3
"""
Launch NEBULA scenarios without the web UI, through the frontend's own queue.

Scenarios are POSTed to /platform/dashboard/deployment/run, exactly what the "Deploy" button does,
so they run one at a time and the rest wait in the queue. Every option the deployment page exposes
can be set (see `--options`), and the parts the page computes in the browser (nodes, nodes_graph,
adjacency matrix, IPs/ports, roles, start node) are regenerated here the same way topology.js does.

Ways to describe scenarios (they combine; later ones win):
  1. Template: --base <exp> takes app/config/<exp>/scenario.json (same topology, attacker, seed),
     or no --base to start from the deployment page defaults.
  2. Overrides: --set KEY=VALUE with dotted keys (attack_params.target_label=4). VALUE is parsed
     as JSON when possible, otherwise taken as a string (dataset=CIFAR10 works without quotes).
  3. Sweeps: --grid KEY=[v1,v2,...] (cartesian product across all --grid), --repeat N.
  4. Spec file: --spec file.yaml|json with the same pieces (see example at the end).

Shortcut keys (not in scenario.json, handled specially):
  attack=<name>          resets attack_params to the page defaults for that attack
  malicious_nodes=[2]    manual attacker selection (sets poisoned_node_percent=0)
  topology_seed=<int>    seed for the Random topology generator (reproducible graphs)
  honeypot.enabled=true  turns the honeypot block on with page defaults (false sends null)
Changing n_nodes, topology, random_topology_probability, federation, deployment or topology_seed
regenerates the graph; otherwise the template's graph is kept as is.

Examples:
  python3 launch_scenarios.py --options
  python3 launch_scenarios.py --base nebula_DFL_2026_10_01_13_50_07 \
      --grid honeypot.sanitization_strategy='["sisa","fed_eraser"]' --title 'UN-{honeypot.sanitization_strategy}'
  python3 launch_scenarios.py --set dataset=CIFAR10 model=ResNet9 n_nodes=20 topology=Random \
      random_topology_probability=0.3 topology_seed=1 rounds=50 attack="Sample Poisoning" \
      malicious_nodes='[2]' attack_params.targeted=true honeypot.enabled=true --go
  python3 launch_scenarios.py --spec experiments/unlearning.yaml --save out_dir   # dry run + dump
  python3 launch_scenarios.py --status

Nothing is launched without --go.

Spec file example (YAML):
  base: nebula_DFL_2026_10_01_13_50_07        # optional
  set: {rounds: 100, attack_params.target_label: 4}
  grid:
    dataset: [MNIST, FashionMNIST]
    honeypot.sanitization_strategy: [gradient_ascent, sisa, fed_eraser]
  scenarios:                                 # optional explicit variants, crossed with the grid
                                             # (a variant may set its own `base` template)
    - {random_topology_probability: 1.0}
    - {random_topology_probability: 0.2, topology_seed: 7}
  repeat: 3
  title: "UN-{dataset}-{honeypot.sanitization_strategy}-p{random_topology_probability}-r{rep}"
"""
import argparse
import copy
import itertools
import json
import os
import random
import sys

import requests

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_ROOT = os.path.join(ROOT, "app", "config")

# ---- Catalog: what the deployment page offers (frontend/templates/deployment.html + js/deployment/*.js)
OPTIONS = {
    "deployment": ["docker", "process", "physical"],
    "federation": ["DFL", "SDFL", "CFL"],
    "topology": ["Fully", "Ring", "Star", "Random"],
    "random_topology_probability": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "dataset": ["MNIST", "FashionMNIST", "EMNIST", "CIFAR10", "CIFAR100"],
    "model": {
        "MNIST": ["MLP", "CNN"], "FashionMNIST": ["MLP", "CNN"], "EMNIST": ["MLP", "CNN"],
        "CIFAR10": ["CNN", "ResNet9", "fastermobilenet", "simplemobilenet", "CNNv2", "CNNv3"],
        "CIFAR100": ["CNN"],
    },
    "iid": [True, False],
    "partition_selection": ["dirichlet", "percent", "balancediid", "unbalancediid"],
    "agg_algorithm": ["FedAvg", "Krum", "TrimmedMean", "Median"],
    "attack": ["No Attack", "Label Flipping", "Sample Poisoning", "Model Poisoning",
               "GLL Neuron Inversion", "Swapping Weights", "Delayer", "Flooding"],
    "attack_params.noise_type": ["Gaussian", "Salt", "S&P"],
    "honeypot.sanitization_strategy": [None, "global_reset", "no_reset", "gradient_ascent",
                                       "influence_function", "sisa", "fed_eraser", "honeypot_guided"],
    "reputation.weighting_factor": ["dynamic", "static"],
    "reputation.metrics": ["model_similarity", "num_messages", "model_arrival_latency",
                           "fraction_parameters_changed"],
    "mobility_type": ["both", "topology", "geo"],
    "scheme_mobility": ["random"],
    "schema_additional_participants": ["random"],
    "sad_candidate_selector": ["Distance", "Random", "Ring", "Fully"],
    "sad_model_handler": ["std", "default", "aggregator"],
    "sar_arbitration_policy": ["sap"],
    "sar_neighbor_policy": ["Distance", "Random", "Ring", "Fully"],
    "sar_training_policy": ["Broad-Propagation Strategy", "Quality-Driven Selection",
                            "Hybrid Training Strategy", "Fast Reboot Training Strategy"],
    "accelerator": ["cpu", "gpu"],
}

# Fields each attack uses, with the page's default values (attack.js getAttackConfig + input defaults)
ATTACK_FIELDS = {
    "No Attack": {},
    "Label Flipping": {"poisoned_sample_percent": 0, "targeted": False, "target_label": 4, "target_changed_label": 7},
    "Sample Poisoning": {"poisoned_sample_percent": 0, "poisoned_noise_percent": 0, "noise_type": "Gaussian",
                         "targeted": False, "target_label": 4},
    "Model Poisoning": {"poisoned_noise_percent": 0, "noise_type": "Gaussian"},
    "GLL Neuron Inversion": {},
    "Swapping Weights": {"layer_idx": 0},
    "Delayer": {"delay": 10, "target_percentage": 100, "selection_interval": 1},
    "Flooding": {"flooding_factor": 100, "target_percentage": 100, "selection_interval": 1},
}
ATTACK_COMMON = {"poisoned_node_percent": 0, "round_start_attack": 1, "round_stop_attack": 10, "attack_interval": 1}

HONEYPOT_DEFAULT = {"enabled": True, "mode": "fixed", "count": 1, "seed": 0.5, "attacker_pivoting": False,
                    "pivot_round": 10, "global_reset": True, "sanitization_strategy": None}

# Deployment page defaults (input values / selected options) for a scenario built from scratch
DEFAULTS = {
    "scenario_title": "", "scenario_description": "", "deployment": "docker", "federation": "DFL",
    "rounds": 10, "topology": "Fully", "n_nodes": 3, "dataset": "MNIST", "iid": False,
    "partition_selection": "dirichlet", "partition_parameter": 0.5, "model": "MLP", "agg_algorithm": "FedAvg",
    "logginglevel": True, "report_status_data_queue": True, "epochs": 1,
    "attack_params": {"attacks": "No Attack", **ATTACK_COMMON},
    "honeypot": None,
    "reputation": {"enabled": False, "initial_reputation": 0.2, "weighting_factor": "dynamic",
                   "metrics": {m: {"enabled": False, "weight": 0} for m in OPTIONS["reputation.metrics"]}},
    "mobility": False, "network_simulation": False, "mobility_type": "both", "radius_federation": 500,
    "scheme_mobility": "random", "round_frequency": 1, "mobile_participants_percent": 100, "random_geo": False,
    "latitude": 38.023522, "longitude": -1.174389,
    "with_sa": False, "strict_topology": False, "sad_candidate_selector": "Distance", "sad_model_handler": "std",
    "sar_arbitration_policy": "sap", "sar_neighbor_policy": "Distance", "sar_training": False,
    "sar_training_policy": "Broad-Propagation Strategy", "random_topology_probability": "0.5",
    "with_trustworthiness": False,
    "robustness_pillar": "20", "resilience_to_attacks": "40", "algorithm_robustness": "40", "client_reliability": "20",
    "privacy_pillar": "15", "technique": "20", "uncertainty": "60", "indistinguishability": "20",
    "fairness_pillar": "15", "selection_fairness": "30", "performance_fairness": "35", "class_distribution": "35",
    "explainability_pillar": "15", "interpretability": "40", "post_hoc_methods": "60",
    "accountability_pillar": "10", "factsheet_completeness": "100",
    "architectural_soundness_pillar": "10", "client_management": "50", "optimization": "50",
    "sustainability_pillar": "15", "energy_source": "50", "hardware_efficiency": "25", "federation_complexity": "25",
    "network_subnet": "172.20.0.0/16", "network_gateway": "172.20.0.1",
    "additional_participants": [], "schema_additional_participants": "random",
    "accelerator": "cpu", "gpu_id": [], "physical_ips": [],
}

TOPOLOGY_KEYS = {"n_nodes", "topology", "random_topology_probability", "federation", "deployment", "topology_seed"}


# ---------------------------------------------------------------------------------------------- helpers
def parse_value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_assignments(items):
    out = {}
    for item in items or []:
        if "=" not in item:
            sys.exit(f"Bad assignment '{item}', expected KEY=VALUE")
        k, v = item.split("=", 1)
        out[k] = parse_value(v)
    return out


def get_dotted(d, key, default=None):
    for p in key.split("."):
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def set_dotted(d, key, value):
    parts = key.split(".")
    for p in parts[:-1]:
        if not isinstance(d.get(p), dict):
            d[p] = {}
        d = d[p]
    d[parts[-1]] = value


def safe_format(template, scenario, extra):
    # str.format treats '.' as attribute access, so substitute each {field} manually
    import re
    def repl(m):
        key = m.group(1)
        if key in extra:
            return str(extra[key])
        return str(get_dotted(scenario, key, ""))
    return re.sub(r"\{([^{}]+)\}", repl, template)


# ---------------------------------------------------------------------------------------------- topology
def generate_graph(n, topology, probability, federation, deployment, seed=None):
    """Same output as topology.js generatePredefinedTopology + updateIPsAndPorts + getMatrix."""
    rng = random.Random(seed)
    if federation == "CFL":
        topology = "Star"
    links = []
    for _ in range(1000):
        links = []
        if topology == "Fully":
            links = [(i, j) for i in range(n) for j in range(i + 1, n)]
        elif topology == "Ring":
            links = list({tuple(sorted((i, (i + 1) % n))) for i in range(n) if n > 1})
        elif topology == "Star":
            links = [(0, i) for i in range(1, n)]
        elif topology == "Random":
            links = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < probability]
        else:
            raise ValueError(f"Unknown topology {topology}")
        if topology != "Random" or _connected(n, links):
            break
    else:
        raise ValueError(f"Could not draw a connected Random graph with n={n}, p={probability}")

    matrix = [[0] * n for _ in range(n)]
    for a, b in links:
        matrix[a][b] = matrix[b][a] = 1

    if federation == "CFL":
        roles = ["server"] + ["trainer"] * (n - 1)
    elif federation == "SDFL":
        agg = rng.randrange(n)
        roles = ["aggregator" if i == agg else "trainer" for i in range(n)]
    else:
        roles = ["aggregator"] * n

    nodes, nodes_graph = {}, {}
    for i in range(n):
        ip = "127.0.0.1" if deployment == "process" else f"192.168.50.{i + 2}"
        neigh = [str(j) for j in range(n) if matrix[i][j]]
        nodes[str(i)] = {"id": str(i), "ip": ip, "port": str(45001 + i), "role": roles[i], "malicious": False,
                         "proxy": False, "start": i == 0, "neighbors": neigh, "links": []}
        nodes_graph[str(i)] = {"id": str(i), "role": roles[i], "malicious": False, "proxy": False, "start": i == 0}
    return nodes, nodes_graph, matrix, topology


def _connected(n, links):
    adj = {i: set() for i in range(n)}
    for a, b in links:
        adj[a].add(b)
        adj[b].add(a)
    seen, stack = {0}, [0]
    while stack:
        for v in adj[stack.pop()] - seen:
            seen.add(v)
            stack.append(v)
    return len(seen) == n


# ---------------------------------------------------------------------------------------------- build
def load_base(base):
    if not base:
        return copy.deepcopy(DEFAULTS)
    path = base if os.path.isfile(base) else os.path.join(CONFIG_ROOT, base, "scenario.json")
    if not os.path.isfile(path):
        sys.exit(f"Template not found: {path}")
    return json.load(open(path))


def build_scenario(base, overrides):
    sc = copy.deepcopy(base)
    ov = dict(overrides)
    attack = ov.pop("attack", None)
    malicious = ov.pop("malicious_nodes", None)
    topo_seed = ov.pop("topology_seed", None)

    if attack is not None:
        prev = sc.get("attack_params") or {}
        sc["attack_params"] = {"attacks": attack,
                               **{k: prev.get(k, v) for k, v in ATTACK_COMMON.items()},
                               **ATTACK_FIELDS.get(attack, {})}
    hp_keys = [k for k in ov if k == "honeypot" or k.startswith("honeypot.")]
    if hp_keys and not isinstance(ov.get("honeypot"), dict) and not sc.get("honeypot"):
        sc["honeypot"] = copy.deepcopy(HONEYPOT_DEFAULT)

    for k, v in ov.items():
        set_dotted(sc, k, v)

    regen = bool(TOPOLOGY_KEYS & (set(ov) | ({"topology_seed"} if topo_seed is not None else set())))
    if regen or "nodes" not in sc or len(sc.get("nodes", {})) != int(sc["n_nodes"]):
        if malicious is None:  # keep the template's attackers when the new graph still has those ids
            kept = [nid for nid, nd in (sc.get("nodes") or {}).items() if nd.get("malicious")]
            malicious = [nid for nid in kept if int(nid) < int(sc["n_nodes"])] or None
        prob = float(sc.get("random_topology_probability") or 0.5)
        nodes, nodes_graph, matrix, topology = generate_graph(
            int(sc["n_nodes"]), sc["topology"], prob, sc["federation"], sc["deployment"], topo_seed)
        sc.update(nodes=nodes, nodes_graph=nodes_graph, matrix=matrix, topology=topology)
        sc["random_topology_probability"] = str(sc.get("random_topology_probability", "0.5"))

    if malicious is not None:
        ids = {str(m) for m in malicious}
        for nid in sc["nodes"]:
            sc["nodes"][nid]["malicious"] = nid in ids
            sc["nodes_graph"][nid]["malicious"] = nid in ids
        sc.setdefault("attack_params", {})["poisoned_node_percent"] = 0
    if (sc.get("attack_params") or {}).get("attacks") == "No Attack":
        for nid in sc["nodes"]:
            sc["nodes"][nid]["malicious"] = sc["nodes_graph"][nid]["malicious"] = False

    hp = sc.get("honeypot")
    if isinstance(hp, dict) and not hp.get("enabled", True):
        sc["honeypot"] = None
    if isinstance(sc.get("honeypot"), dict):
        strat = sc["honeypot"].get("sanitization_strategy")
        if strat in ("global_reset", "no_reset"):
            sc["honeypot"]["global_reset"] = strat == "global_reset"
    return sc


def validate(sc):
    errors, warnings = [], []

    def check(key, value, allowed):
        if value not in allowed:
            errors.append(f"{key}={value!r} not in {allowed}")

    for key in ("deployment", "federation", "topology", "dataset", "partition_selection", "agg_algorithm",
                "mobility_type", "sad_candidate_selector", "sad_model_handler", "sar_arbitration_policy",
                "sar_neighbor_policy", "sar_training_policy", "accelerator"):
        check(key, sc.get(key), OPTIONS[key])
    check("model", sc.get("model"), OPTIONS["model"].get(sc.get("dataset"), []))
    ap = sc.get("attack_params") or {}
    check("attack_params.attacks", ap.get("attacks"), OPTIONS["attack"])
    if "noise_type" in ap:
        check("attack_params.noise_type", ap["noise_type"], OPTIONS["attack_params.noise_type"])
    hp = sc.get("honeypot")
    if hp:
        strat = hp.get("sanitization_strategy")
        base_strat = strat.split(":", 1)[0] if isinstance(strat, str) else strat
        check("honeypot.sanitization_strategy", base_strat, OPTIONS["honeypot.sanitization_strategy"])
        if isinstance(strat, str) and ":" in strat:
            known = {"no_reseed", "no_unlearn", "no_watch", "no_propagation", "no_repair", "bait_stop", "trigger_inv", "ledger", "distill", "head_reset", "no_schedule", "no_sync", "false_alarm", "deep_reset", "shallow_reset", "no_resume", "late_start"}
            bad = {f for f in strat.split(":", 1)[1].split(",") if f.strip() and f.strip() not in known}
            if bad:
                errors.append(f"unknown strategy modifiers {sorted(bad)} (known: {sorted(known)})")
    check("reputation.weighting_factor", (sc.get("reputation") or {}).get("weighting_factor"),
          OPTIONS["reputation.weighting_factor"])
    if sc.get("federation") == "CFL" and sc.get("topology") != "Star":
        errors.append("CFL requires topology=Star")
    n = int(sc.get("n_nodes", 0))
    if n < 1 or len(sc.get("nodes", {})) != n:
        errors.append(f"n_nodes={n} but {len(sc.get('nodes', {}))} nodes generated")
    if not sc.get("scenario_title"):
        errors.append("scenario_title is empty (use --title or --set scenario_title=...)")

    mal = [nid for nid, nd in sc.get("nodes", {}).items() if nd.get("malicious")]
    if ap.get("attacks") not in (None, "No Attack") and not mal and not ap.get("poisoned_node_percent"):
        warnings.append("attack selected but no malicious node (set malicious_nodes or "
                        "attack_params.poisoned_node_percent)")
    if ap.get("attacks") not in (None, "No Attack") and ap.get("round_stop_attack", 0) < sc.get("rounds", 0):
        warnings.append(f"attack stops at round {ap.get('round_stop_attack')} of {sc.get('rounds')}")
    return errors, warnings


def expand(spec, cli_set, cli_grid, cli_repeat, cli_title):
    base = load_base(spec.get("base"))
    common = {**spec.get("set", {}), **cli_set}
    grid = {**spec.get("grid", {}), **cli_grid}
    variants = spec.get("scenarios") or [{}]
    repeat = cli_repeat or spec.get("repeat", 1)
    title_tpl = cli_title or spec.get("title")

    keys = list(grid)
    combos = list(itertools.product(*[grid[k] for k in keys])) if keys else [()]
    out = []
    for variant in variants:
        for combo in combos:
            for rep in range(1, repeat + 1):
                ov = {**common, **variant, **dict(zip(keys, combo))}
                # a variant may bring its own template ("base"), e.g. to clone a whole batch
                variant_base = load_base(ov.pop("base")) if "base" in ov else base
                sc = build_scenario(variant_base, ov)
                if title_tpl:
                    sc["scenario_title"] = safe_format(title_tpl, {**sc, **ov}, {"rep": rep})
                elif repeat > 1:
                    sc["scenario_title"] = f"{sc.get('scenario_title', 'scenario')}-r{rep}"
                out.append(sc)
    return out


# ---------------------------------------------------------------------------------------------- frontend
def login(url, user, password):
    s = requests.Session()
    r = s.post(f"{url}/platform/login", data={"user": user, "password": password})
    if r.status_code != 200:
        sys.exit(f"Login failed ({r.status_code}): {r.text[:200]}")
    return s


def summary_line(sc):
    ap = sc.get("attack_params") or {}
    hp = sc.get("honeypot") or {}
    mal = [nid for nid, nd in sc["nodes"].items() if nd.get("malicious")]
    edges = sum(map(sum, sc["matrix"])) // 2
    return (f"{sc['scenario_title']}: {sc['federation']} {sc['dataset']}/{sc['model']} {sc['agg_algorithm']} "
            f"rounds={sc['rounds']} nodes={sc['n_nodes']} {sc['topology']}(edges={edges}) "
            f"attack={ap.get('attacks')} malicious={mal or ap.get('poisoned_node_percent', 0)} "
            f"honeypot={'on/' + str(hp.get('sanitization_strategy')) if hp else 'off'} "
            f"reputation={'on' if (sc.get('reputation') or {}).get('enabled') else 'off'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("NEBULA_URL", "http://localhost:6060"))
    ap.add_argument("--user", default=os.environ.get("NEBULA_USER", "admin"))
    ap.add_argument("--password", default=os.environ.get("NEBULA_PASSWORD", "admin"))
    ap.add_argument("--spec", help="YAML/JSON file with base/set/grid/scenarios/repeat/title")
    ap.add_argument("--base", help="template: experiment name or path to a scenario.json")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="overrides (dotted keys)")
    ap.add_argument("--grid", nargs="*", default=[], metavar="KEY=[...]", help="sweep values (cartesian)")
    ap.add_argument("--strategies", nargs="*", help="shortcut for --grid honeypot.sanitization_strategy=[...]")
    ap.add_argument("--repeat", type=int, help="repetitions of each scenario")
    ap.add_argument("--title", help="title template, e.g. 'UN-{dataset}-{honeypot.sanitization_strategy}-r{rep}'")
    ap.add_argument("--save", metavar="DIR", help="write each generated scenario JSON to DIR")
    ap.add_argument("--go", action="store_true", help="actually enqueue (default: dry run)")
    ap.add_argument("--options", action="store_true", help="list every configurable option and exit")
    ap.add_argument("--status", action="store_true", help="print the running scenario and exit")
    args = ap.parse_args()

    if args.options:
        print(json.dumps({"choices": OPTIONS, "attack_fields": ATTACK_FIELDS, "attack_common": ATTACK_COMMON,
                          "honeypot_defaults": HONEYPOT_DEFAULT, "all_keys_with_defaults": DEFAULTS},
                         indent=2, default=str))
        return

    if args.status:
        s = login(args.url, args.user, args.password)
        info = s.get(f"{args.url}/platform/api/dashboard/runningscenario").json()
        print(json.dumps({k: info.get(k) for k in ("name", "title", "scenario_status", "start_time")}, indent=2))
        return

    spec = {}
    if args.spec:
        text = open(args.spec).read()
        if args.spec.endswith((".yaml", ".yml")):
            import yaml
            spec = yaml.safe_load(text) or {}
        else:
            spec = json.loads(text)
    if args.base:
        spec["base"] = args.base
    grid = parse_assignments(args.grid)
    for k, v in grid.items():
        if not isinstance(v, list):
            sys.exit(f"--grid {k} needs a JSON list")
    if args.strategies:
        grid["honeypot.sanitization_strategy"] = args.strategies
        if not args.title and not spec.get("title"):
            args.title = "TEST-UN-{honeypot.sanitization_strategy}"

    scenarios = expand(spec, parse_assignments(args.set), grid, args.repeat, args.title)

    failed = False
    for i, sc in enumerate(scenarios, 1):
        errors, warnings = validate(sc)
        print(f"[{i}] {summary_line(sc)}")
        for w in warnings:
            print(f"     warning: {w}")
        for e in errors:
            print(f"     ERROR: {e}")
        failed |= bool(errors)

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        for i, sc in enumerate(scenarios, 1):
            json.dump(sc, open(os.path.join(args.save, f"{i:02d}_{sc['scenario_title']}.json"), "w"), indent=2)
        print(f"Saved {len(scenarios)} scenario JSON(s) to {args.save}")

    if failed:
        sys.exit("Fix the errors above; nothing was launched.")
    if not args.go:
        print(f"Dry run: {len(scenarios)} scenario(s). Add --go to enqueue.")
        return

    s = login(args.url, args.user, args.password)
    r = s.post(f"{args.url}/platform/dashboard/deployment/run", json=scenarios, allow_redirects=False)
    if r.status_code >= 400:
        sys.exit(f"Enqueue failed: {r.status_code} {r.text[:300]}")
    print(f"Enqueued {len(scenarios)} scenario(s) (HTTP {r.status_code}).")


if __name__ == "__main__":
    main()
