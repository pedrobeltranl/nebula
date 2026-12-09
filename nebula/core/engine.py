import asyncio
import hashlib
import json
import logging
import os
import random
import socket
import time

import docker

from nebula.core.noderole import factory_role_behavior, change_role_behavior, Role, RoleBehavior
from nebula.addons.functions import print_msg_box
from nebula.addons.reporter import Reporter
from nebula.addons.reputation.reputation import Reputation
from nebula.core.addonmanager import AddondManager
from nebula.core.aggregation.aggregator import create_aggregator
from nebula.core.eventmanager import EventManager
from nebula.core.nebulaevents import (
    AggregationEvent,
    ExperimentFinishEvent,
    RoundEndEvent,
    RoundStartEvent,
    UpdateNeighborEvent,
    UpdateReceivedEvent,
    ExperimentFinishEvent,
    ModelPropagationEvent,
    GlobalModelResetEvent,
)
from nebula.core.network.communications import CommunicationsManager
from nebula.core.role import Role, factory_node_role
from nebula.core.situationalawareness.situationalawareness import SituationalAwareness
from nebula.core.utils.locker import Locker

logging.getLogger("requests").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("fsspec").setLevel(logging.WARNING)
logging.getLogger("matplotlib").setLevel(logging.ERROR)
logging.getLogger("aim").setLevel(logging.ERROR)
logging.getLogger("plotly").setLevel(logging.ERROR)

import pdb
import sys

from nebula.config.config import Config
from nebula.core.training.lightning import Lightning
import copy
import numpy as np
try:
    import torch
except Exception:
    torch = None
import types


def handle_exception(exc_type, exc_value, exc_traceback):
    logging.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    pdb.set_trace()
    pdb.post_mortem(exc_traceback)


def signal_handler(sig, frame):
    print("Signal handler called with signal", sig)
    print("Exiting gracefully")
    sys.exit(0)


def print_banner():
    banner = """
                    ███╗   ██╗███████╗██████╗ ██╗   ██╗██╗      █████╗
                    ████╗  ██║██╔════╝██╔══██╗██║   ██║██║     ██╔══██╗
                    ██╔██╗ ██║█████╗  ██████╔╝██║   ██║██║     ███████║
                    ██║╚██╗██║██╔══╝  ██╔══██╗██║   ██║██║     ██╔══██║
                    ██║ ╚████║███████╗██████╔╝╚██████╔╝███████╗██║  ██║
                    ╚═╝  ╚═══╝╚══════╝╚═════╝  ╚═════╝ ╚══════╝╚═╝  ╚═╝
                      A Platform for Decentralized Federated Learning

                      Developed by:
                       • Enrique Tomás Martínez Beltrán
                       • Alberto Huertas Celdrán
                       • Alejandro Avilés Serrano
                       • Fernando Torres Vega

                      https://nebula-dfl.com / https://nebula-dfl.eu
            """
    logging.info(f"\n{banner}\n")


class _ResetThresholds(dict):
    """dict of per-source thresholds with a default for sources not in it."""

    def __init__(self, data, default):
        super().__init__(data)
        self.default = default

    def get(self, key, fallback=None):
        return super().get(key, self.default)


class Engine:
    @property
    def _convicted_attacker(self):
        return self.__dict__.get("_last_convicted_attacker")

    @_convicted_attacker.setter
    def _convicted_attacker(self, value):
        # Every attacker ever convicted is remembered: with two attackers, overwriting the single slot made the
        # first one "unknown" again and a later honeypot re-contained it (extra reset; 2-attacker r2).
        self.__dict__["_last_convicted_attacker"] = value
        if value:
            self.__dict__.setdefault("_all_convicted_attackers", set()).add(value)

    def __init__(
        self,
        model,
        datamodule,
        config=Config,
        trainer=Lightning,
        security=False,
    ):
        self.config = config
        self.idx = config.participant["device_args"]["idx"]
        self.experiment_name = config.participant["scenario_args"]["name"]
        self.ip = config.participant["network_args"]["ip"]
        self.port = config.participant["network_args"]["port"]
        self.addr = config.participant["network_args"]["addr"]

        self.name = config.participant["device_args"]["name"]
        try:
            self.client = docker.from_env()
        except Exception:
            self.client = None

        print_banner()

        self._trainer = None
        self._aggregator = None
        self.round = None
        self.total_rounds = None
        self.federation_nodes = set()
        self._federation_nodes_lock = Locker("federation_nodes_lock", async_lock=True)
        self.initialized = False
        self.log_dir = os.path.join(config.participant["tracking_args"]["log_dir"], self.experiment_name)

        self.security = security

        self._trainer = trainer(model, datamodule, config=self.config)
        self._aggregator = create_aggregator(config=self.config, engine=self)

        # Optional enforced LR: set to 0.001 so resets will apply this LR across nodes
        # and it will be honored by any trainer LR updates via the wrapper below.
        self._enforced_lr = 0.001

        # If trainer exposes `update_model_learning_rate`, wrap it so it honors enforced LR.
        try:
            if hasattr(self._trainer, 'update_model_learning_rate'):
                # keep original
                try:
                    self._trainer._orig_update_model_learning_rate = self._trainer.update_model_learning_rate
                except Exception:
                    self._trainer._orig_update_model_learning_rate = None

                def _wrapped_update_model_learning_rate(lr):
                    try:
                        enforced = getattr(self, '_enforced_lr', None)
                        use_lr = enforced if enforced is not None else lr
                        if hasattr(self._trainer, '_orig_update_model_learning_rate') and self._trainer._orig_update_model_learning_rate:
                            return self._trainer._orig_update_model_learning_rate(use_lr)
                        # fallback: try to set optimizer param_groups
                        try:
                            opt = getattr(self._trainer.model, '_optimizer', None) or getattr(self._trainer, 'optimizer', None)
                            if opt:
                                for g in getattr(opt, 'param_groups', []):
                                    if 'lr' in g:
                                        g['lr'] = use_lr
                        except Exception:
                            pass
                    except Exception:
                        pass

                # bind wrapper to trainer instance
                try:
                    self._trainer.update_model_learning_rate = types.MethodType(lambda self_tr, lr: _wrapped_update_model_learning_rate(lr), self._trainer)
                except Exception:
                    # last resort: assign function directly
                    self._trainer.update_model_learning_rate = _wrapped_update_model_learning_rate
        except Exception:
            pass

        # Ensure log directory exists for snapshot outputs
        try:
            os.makedirs(self.log_dir, exist_ok=True)
        except Exception:
            pass

        # Write an initial system snapshot for comparison (startup)
        try:
            snapshot = self._collect_snapshot_sync("startup")
            self._write_snapshot(snapshot)
        except Exception:
            logging.warning("[Engine] Failed to write startup snapshot.")

        # Snapshot initial model state so we can fully restore on global reset
        try:
            self._initial_model_state = copy.deepcopy(self.trainer.model.state_dict())
        except Exception:
            self._initial_model_state = None

        self._secure_neighbors = []
        self._is_malicious = self.config.participant["adversarial_args"]["attack_params"]["attacks"] != "No Attack"

        role = config.participant["device_args"]["role"]
        self._role_behavior: RoleBehavior = factory_role_behavior(role, self, config)
        self._role_behavior_performance_lock = Locker("role_behavior_performance_lock", async_lock=True)

        print_msg_box(
            msg=f"Name {self.name}\nRole: {self._role_behavior.get_role_name()}",
            indent=2,
            title="Node information",
        )

        msg = f"Trainer: {self._trainer.__class__.__name__}"
        msg += f"\nDataset: {self.config.participant['data_args']['dataset']}"
        msg += f"\nIID: {self.config.participant['data_args']['iid']}"
        msg += f"\nModel: {model.__class__.__name__}"
        msg += f"\nAggregation algorithm: {self._aggregator.__class__.__name__}"
        msg += f"\nNode behavior: {'malicious' if self._is_malicious else 'benign'}"
        print_msg_box(msg=msg, indent=2, title="Scenario information")
        print_msg_box(
            msg=f"Logging type: {self._trainer.logger.__class__.__name__}",
            indent=2,
            title="Logging information",
        )

        self.learning_cycle_lock = Locker(name="learning_cycle_lock", async_lock=True)
        self.federation_setup_lock = Locker(name="federation_setup_lock", async_lock=True)
        self.federation_ready_lock = Locker(name="federation_ready_lock", async_lock=True)
        self.round_lock = Locker(name="round_lock", async_lock=True)
        self._round_in_process_lock = Locker("round_in_process_lock", async_lock=True)

        # Deduplication dictionary for block_neighbor_flood messages (to prevent re-forwarding duplicates)
        self._processed_block_neighbor_floods = {}
        self._processed_model_reset_floods = {}
        self._warmup_rounds = 0 # Rounds remaining for learning rate boost
        self._recovery_rounds = 0 # Rounds remaining for post-poisoning recovery boost
        self._pending_reset_round = None # Round scheduled for global model reset
        self._original_batch_size = None # Stores scenario batch size for temporary recovery adjustments
        # Post-correction watch state for honeypot-guided unlearning: after a correction
        # pass, the node keeps re-checking the backdoor signature for a few rounds in case
        # it reappears (e.g. from continuing to aggregate with another still-contaminated
        # honest neighbor that hadn't been cleaned yet), and re-triggers cleanup if so,
        # rather than cleaning once at conviction time and never looking again.
        # theta_bait of the dual model, set each round by the DecoyNode (HoneypotRoleBehavior) and sent
        # only to neighbors still in TESTING; the trainer's own model is theta_clean.
        self.honeypot_bait_params = None
        # Nodes the honeypot has ordered to clean under honeypot-guided recovery; they must not keep
        # receiving the bait model (see propagator._propagate and _execute_containment_protocol).
        self.honeypot_no_bait = set()
        # Pending honeypot-guided reseed (see _maybe_run_unlearning / _check_reseed_verification).
        self._reseed_pending = None
        self._cleanup_set = set()
        self._last_neighbor_models = {}
        self._recovered_trigger = None
        self._head_reset_seed = None
        self._head_reset_depth = "deep"  # "full" when the honeypot finds the attacker densely connected
        self._head_reset_round = None  # round (from the KILL ORDER) at which every node resets, after aggregating
        self._head_reset_scheduled = False
        self._head_reset_applied_round = None
        self._neighbor_reset_round = {}  # neighbour -> round at which it announced its own head reset
        self._convicted_attacker = None
        # Third-party unlearning audit run by the honeypot after a conviction (see _honeypot_audit_round).
        self._audit = None
        self._unlearning_watch = None # dict: {honey_map, patch_size, dominant_target,
                                       #        verified_round, local_streak_required,
                                       #        rounds_remaining} or None if no active watch

        self.config.reload_config_file()

        self._cm = CommunicationsManager(engine=self)
        # Registrar flooding de topología y reputación
        self._cm.register_topology_flood_callbacks()
        self._cm.register_reputation_flood_callbacks()

        self._reporter = Reporter(config=self.config, trainer=self.trainer)

        self._sinchronized_status = True
        self.sinchronized_status_lock = Locker(name="sinchronized_status_lock")

        self.trainning_in_progress_lock = Locker(name="trainning_in_progress_lock", async_lock=True)

        event_manager = EventManager.get_instance(verbose=False)
        self._addon_manager = AddondManager(self, self.config)

        # Additional Components
        if "situational_awareness" in self.config.participant:
            self._situational_awareness = SituationalAwareness(self.config, self)
        else:
            self._situational_awareness = None

        dataset_args = self.config.participant.get("device_args", {})
        defense_args = self.config.participant.get("defense_args", {})
        reputation_config = defense_args.get("reputation", {})
        honeypot_defense = defense_args.get("honeypot", {})

        is_honeypot_defense_active = honeypot_defense.get("enabled", False)
        reputation_enabled = reputation_config.get("enabled", False)

        if (reputation_enabled or is_honeypot_defense_active) and not self._is_malicious:
            self._reputation = Reputation(engine=self, config=self.config)
        elif self._is_malicious:
            logging.info("😈 I am malicious: Disabling Reputation system to accept all victims.")

        # Shadow Banning List (Emergency Defense without Disconnection)
        self._shadow_banned_nodes = set()
        # [FIX] Flag to wait for Handover confirmation
        self._waiting_honeypot_handover = False
        self.blacklist = set()

        # Subscribe to GlobalModelResetEvent to restore model and rotate metrics locally
        try:
            asyncio.create_task(EventManager.get_instance().subscribe_node_event(GlobalModelResetEvent, self._handle_global_model_reset))
        except Exception:
            pass

        # Subscribe to control message to enforce baseline LR on demand
        try:
            asyncio.create_task(EventManager.get_instance().subscribe(("control", "enforce_baseline_lr"), self._control_enforce_lr_callback))
        except Exception:
            pass

    async def _handle_global_model_reset(self, event):
        """Engine-level handler for GlobalModelResetEvent: restore initial model."""
        logging.warning("[Engine] GlobalModelResetEvent received: restoring initial model.")

        # 1) Restore model snapshot if available
        try:
            if getattr(self, '_initial_model_state', None) is not None:
                try:
                    self.trainer.model.load_state_dict(self._initial_model_state)
                    logging.info("[Engine] Initial model state restored.")
                except Exception as e:
                    logging.error(f"[Engine] Failed to restore initial model state: {e}")

                # Reset optimizer state if model exposes helper
                try:
                    if hasattr(self.trainer.model, 'reset_optimizer_state'):
                        self.trainer.model.reset_optimizer_state()
                    elif hasattr(self.trainer.model, '_optimizer') and self.trainer.model._optimizer:
                        self.trainer.model._optimizer.state.clear()
                        logging.info("[Engine] Optimizer state cleared.")
                        # Ensure learning rate is restored to baseline after clearing optimizer state
                        try:
                            # prefer enforced LR if present, else configured baseline
                            enforced = getattr(self, '_enforced_lr', None)
                            baseline_lr = enforced if enforced is not None else self.config.participant.get("training_args", {}).get("learning_rate", None)
                            opt = self.trainer.model._optimizer
                            if baseline_lr is not None and opt is not None:
                                for g in getattr(opt, 'param_groups', []):
                                    if 'lr' in g:
                                        g['lr'] = baseline_lr
                                logging.info(f"[Engine] Optimizer LRs set to baseline {baseline_lr} after reset.")
                                try:
                                    if hasattr(self.trainer, 'update_model_learning_rate'):
                                        self.trainer.update_model_learning_rate(baseline_lr)
                                except Exception:
                                    pass
                        except Exception:
                            pass
                except Exception:
                    pass

        except Exception as e:
            logging.error(f"[Engine] Error during model restore: {e}")

        # Small grace to allow reputation/network blacklists to apply
        try:
            await asyncio.sleep(1)
        except Exception:
            pass

        # Write a post-reset snapshot for debugging/comparison
        try:
            snapshot = await self._collect_snapshot_async("post_reset")
            self._write_snapshot(snapshot)
        except Exception:
            logging.warning("[Engine] Failed to write post-reset snapshot.")

    async def _control_enforce_lr_callback(self, source, message):
        """Handle incoming control message to enforce baseline LR.

        If the message contains a JSON `log` with key `lr`, that LR will be applied;
        otherwise the configured baseline in `training_args.learning_rate` is used.
        """
        try:
            logging.info(f"[Engine] Received enforce_baseline_lr command from {source}")
            lr = None
            try:
                raw = getattr(message, 'log', None)
                if isinstance(raw, bytes):
                    raw = raw.decode('utf-8', errors='ignore')
                if raw:
                    try:
                        payload = json.loads(raw)
                        lr = payload.get('lr', None)
                    except Exception:
                        # not JSON — ignore
                        lr = None
            except Exception:
                lr = None

            try:
                if lr is not None:
                    # persist enforced LR so future resets/shocks use it
                    try:
                        self._enforced_lr = float(lr)
                    except Exception:
                        self._enforced_lr = lr
                    self._enforce_baseline_learning_rate_override(lr)
                    logging.info(f"[Engine] Enforced LR={lr} via control message and persisted setting.")
                else:
                    self._enforce_baseline_learning_rate()
                    logging.info("[Engine] Enforced configured baseline LR via control message.")
            except Exception as e:
                logging.warning(f"[Engine] Failed to enforce baseline LR on control command: {e}")
        except Exception:
            pass

    def broadcast_enforce_baseline_lr(self, lr: float = None):
        """Send a control message to all connected neighbors requesting they enforce baseline LR.

        If `lr` is provided, that value will be applied by receivers. Otherwise receivers
        apply the configured baseline in `training_args.learning_rate`.
        """
        try:
            payload = None
            if lr is not None:
                try:
                    payload = json.dumps({"lr": float(lr)})
                except Exception:
                    payload = None

            msg = self.cm.create_message("control", "enforce_baseline_lr", log=payload)
            # persist locally as well so immediate future actions honor this lr
            if lr is not None:
                try:
                    self._enforced_lr = float(lr)
                except Exception:
                    self._enforced_lr = lr
            neighbors = list(self.cm.connections.keys()) if hasattr(self.cm, 'connections') else []
            for n in neighbors:
                try:
                    asyncio.create_task(self.cm.send_message(n, msg))
                except Exception:
                    pass
            logging.info(f"[Engine] Broadcasted enforce_baseline_lr to {len(neighbors)} neighbors (lr={lr}).")
        except Exception as e:
            logging.warning(f"[Engine] Failed to broadcast enforce_baseline_lr: {e}")

    def _enforce_baseline_learning_rate_override(self, lr: float):
        """Apply a specific LR value directly to the optimizer param_groups."""
        try:
            if lr is None:
                return
            opt = None
            mdl = getattr(self.trainer, 'model', None)
            if mdl is not None and hasattr(mdl, '_optimizer') and getattr(mdl, '_optimizer'):
                opt = getattr(mdl, '_optimizer')
            elif hasattr(self.trainer, 'optimizer') and getattr(self.trainer, 'optimizer'):
                opt = getattr(self.trainer, 'optimizer')
            elif hasattr(self.trainer, '_optimizer') and getattr(self.trainer, '_optimizer'):
                opt = getattr(self.trainer, '_optimizer')
            if opt is None:
                return
            for g in getattr(opt, 'param_groups', []):
                if 'lr' in g:
                    g['lr'] = float(lr)
            try:
                if hasattr(self.trainer, 'update_model_learning_rate'):
                    self.trainer.update_model_learning_rate(float(lr))
            except Exception:
                pass
        except Exception as e:
            logging.warning(f"[Engine] Failed to apply override LR: {e}")

    def _state_checksum(self, state_dict):
        """Compute a stable SHA1 checksum for a model state_dict."""
        m = hashlib.sha1()
        try:
            for k in sorted(state_dict.keys()):
                v = state_dict[k]
                m.update(k.encode())
                try:
                    arr = v.detach().cpu().numpy()
                    m.update(arr.tobytes())
                except Exception:
                    # Fallback: include dtype/shape information
                    try:
                        m.update(str(type(v)).encode())
                    except Exception:
                        pass
        except Exception:
            pass
        return m.hexdigest()

    def _write_snapshot(self, snapshot: dict):
        """Append a JSON line with snapshot to a node-specific file in `log_dir`."""
        try:
            path = os.path.join(self.log_dir, f"{self.name}_snapshots.jsonl")
            with open(path, "a") as fh:
                fh.write(json.dumps(snapshot) + "\n")
        except Exception as e:
            logging.warning(f"[Engine] Could not write snapshot file: {e}")

    def _maybe_save_checkpoint(self, checkpoint_interval: int = 1):
        """Save a full weight checkpoint every `checkpoint_interval` rounds (every round by default,
        so ASR can be measured right before and right after the unlearning correction).

        Written to `<log_dir>/checkpoints/<name>_round<N>.pt`, so unlearning
        strategies that need a clean prior state to retrain or reconstruct
        from (SISA-style sharded retraining, FedEraser-style reconstruction)
        have a recent checkpoint to fall back to. Best-effort: a failure here
        must never interrupt training.
        """
        try:
            if self.round is None or self.round % checkpoint_interval != 0:
                return
            import torch

            checkpoint_dir = os.path.join(self.log_dir, "checkpoints")
            os.makedirs(checkpoint_dir, exist_ok=True)
            path = os.path.join(checkpoint_dir, f"{self.name}_round{self.round}.pt")
            torch.save(self.trainer.model.state_dict(), path)
            logging.debug(f"[Engine] Saved checkpoint for round {self.round} at {path}")
        except Exception as e:
            logging.warning(f"[Engine] Could not save checkpoint at round {self.round}: {e}")

    COLLAPSE_TARGET_RATE = 0.50   # above: model collapsed toward the attacker's class -> reseed first
    INHERITED_TARGET_RATE = 0.05  # above: partially inherited contamination -> unlearn directly

    async def _target_class_rate(self, dominant_target, per_class: int = 32):
        """Share of this node's own class-balanced clean samples (label != dominant_target, no trigger)
        that its current model predicts as the attacker's target class. Measures how much of the
        attack (a collapse toward dominant_target) this node has inherited. None if not measurable."""
        if dominant_target is None:
            return None
        try:
            import torch
            base = self._local_train_set()
            idx = [i for i in self._class_balanced_indices(base, per_class=per_class) if self._label_of(base, i) != dominant_target]
            if not idx:
                return None
            loader = torch.utils.data.DataLoader(torch.utils.data.Subset(base, idx), batch_size=len(idx), shuffle=False)
            x, _ = next(iter(loader))
            model = self.trainer.model
            device = next(model.parameters()).device
            was_training = model.training
            model.eval()
            with torch.no_grad():
                rate = (model(x.to(device)).argmax(dim=1) == int(dominant_target)).float().mean().item()
            if was_training:
                model.train()
            return rate
        except Exception as e:
            logging.warning(f"[Engine] Could not measure target-class rate: {e}")
            return None

    def _label_of(self, dataset, i):
        cache = getattr(self, "_label_index_cache", None)
        if cache is not None and cache[0] is dataset:
            for c, idxs in cache[1].items():
                if i in idxs:
                    return c
        label = dataset[i][1]
        return label.item() if hasattr(label, "item") else int(label)

    async def _reseed_now(self):
        """Replace this node's (collapsed) model with the sample-weighted average of the latest models
        received from its clean neighbours: not the attacker, not blocked, not another node being
        cleaned (cleanup_set, which includes the honeypot and its bait). Returns the neighbours used,
        or [] if none is available (the caller then falls back to the aggregation-time reseed).

        First attempt (HoneypotGuided-v8, CIFAR10 p=0.2) reseeded inside the next aggregation and
        never fired in 5 of 5 collapsed victims: after conviction the rounds are desynchronised and
        the clean neighbour's model kept missing that aggregation (e.g. node 7 aggregated only its
        own model), so the victims waited two rounds and fell back to repair -- slower than v7.
        """
        import torch
        reputation = getattr(self, "_reputation", None)
        excluded = set(getattr(self, "_cleanup_set", ()) or ()) | set(getattr(reputation, "permanently_blocked", None) or ()) \
            | set(getattr(self, "blacklist", None) or ()) | {self.addr}
        clean = {src: mw for src, mw in self._last_neighbor_models.items() if src not in excluded}
        if not clean:
            return []
        async with self.trainning_in_progress_lock:
            model = self.trainer.model
            current = model.state_dict()
            total = float(sum(w for _, w in clean.values())) or float(len(clean))
            new_state = {}
            for k, v in current.items():
                if v.dtype.is_floating_point and all(k in m for m, _ in clean.values()):
                    acc = torch.zeros_like(v)
                    for m, w in clean.values():
                        acc += m[k].to(v.device, dtype=v.dtype) * (float(w) / total if total else 1.0 / len(clean))
                    new_state[k] = acc
                else:
                    new_state[k] = v
            model.load_state_dict(new_state)
        return sorted(clean)

    async def _local_repair(self, steps: int = 20):
        """A few descent steps on this node's own clean local data (no trigger), after a reseed.
        The reseed copies the neighbours' average, which drops the node's specialisation on its own
        non-IID data; observed HoneypotGuided-v9: fastest early recovery of any strategy but final victim
        F1 0.640-0.641 vs 0.650-0.656 when the victim kept (and repaired) its own model."""
        import torch
        if "no_repair" in self._strategy_flags():
            return 0
        async with self.trainning_in_progress_lock:
            model = self.trainer.model
            device = next(model.parameters()).device
            base = self._local_train_set()
            loader = torch.utils.data.DataLoader(base, batch_size=getattr(self.trainer.datamodule, "batch_size", 32), shuffle=True)
            criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())
            lr = self.config.participant.get("training_args", {}).get("learning_rate") or getattr(model, "learning_rate", 0.01)
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            model.train()
            done = 0
            while done < steps:
                for xb, yb in loader:
                    opt.zero_grad()
                    criterion(model(xb.to(device)), yb.to(device)).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    opt.step()
                    done += 1
                    if done >= steps:
                        break
        return done

    async def _honeypot_guided_recovery(self, honey_map, patch_size, verified_round, local_streak_required,
                                        dominant_target, contamination_rounds):
        """Severity-aware honeypot-guided recovery. The honeypot knows the attacker's target class, so
        each node measures how much of the attack it inherited and picks the cheapest sufficient remedy:
          * collapsed (target-class rate > COLLAPSE_TARGET_RATE): its own model carries no useful
            knowledge left -> verified reseed from clean neighbours, then corrective unlearning only if
            the signature survives (repairing a collapsed model is slower than discarding it; observed
            HoneypotGuided-v7 r2 node 7 stuck at F1 0.06-0.10 for 3 rounds vs ~0.42 next round under
            plain containment);
          * partially contaminated (> INHERITED_TARGET_RATE, or honeypot signature > 10%): targeted
            unlearning on its own model, keeping what it learned correctly -- the case unlearning is for;
          * clean: no change, post-correction watch only.
        """
        flags = self._strategy_flags()
        if flags & {"trigger_inv", "ledger", "distill", "head_reset"}:
            await self._recovery_v11(honey_map, patch_size, verified_round, local_streak_required,
                                     dominant_target, contamination_rounds, flags)
            return
        ascent_steps, synth_steps = self._scale_unlearning_effort(contamination_rounds)
        kwargs = dict(
            honey_map=honey_map, patch_size=patch_size, verified_round=verified_round,
            local_streak_required=local_streak_required, dominant_target=dominant_target,
            num_ascent_steps=ascent_steps, clean_synth_steps=synth_steps,
        )
        target_rate = await self._target_class_rate(dominant_target)
        signature = await self._honeypot_compliant_rate(honey_map, patch_size)
        tr = f"{target_rate:.2%}" if target_rate is not None else "n/a"
        sg = f"{signature:.2%}" if signature is not None else "n/a"
        if target_rate is not None and target_rate > self.COLLAPSE_TARGET_RATE and "no_reseed" not in flags:
            used = await self._reseed_now()
            if used:
                await self._local_repair()
            if not used:
                self._reseed_pending = {"armed_round": self.round, "reseeded_round": None, "unlearn_kwargs": kwargs}
                logging.warning(
                    f"[Engine] 🌱 Recovery: COLLAPSED (target-class rate {tr}, signature {sg}), no clean neighbour "
                    "model yet -> reseed at the next aggregation, verify, then unlearn if needed."
                )
                return
            t2 = await self._target_class_rate(dominant_target)
            s2 = await self._honeypot_compliant_rate(honey_map, patch_size)
            t2s = f"{t2:.2%}" if t2 is not None else "n/a"
            s2s = f"{s2:.2%}" if s2 is not None else "n/a"
            if t2 is not None and t2 > self.INHERITED_TARGET_RATE and "no_unlearn" not in flags:
                logging.warning(
                    f"[Engine] 🌱 Recovery: COLLAPSED (target-class rate {tr}) -> reseeded from {used} + local repair; still "
                    f"contaminated (target-class rate {t2s}, signature {s2s}) -> honeypot-guided unlearning."
                )
                await self.unlearn_honeypot_guided(**kwargs)
            else:
                logging.warning(
                    f"[Engine] 🌱 Recovery: COLLAPSED (target-class rate {tr}) -> reseeded from {used} + local repair; clean now "
                    f"(target-class rate {t2s}, signature {s2s}) -> watch only."
                )
                self._unlearning_watch = {
                    "honey_map": honey_map, "patch_size": patch_size, "dominant_target": dominant_target,
                    "verified_round": verified_round, "local_streak_required": local_streak_required,
                    "rounds_remaining": 5, "verify_threshold": 0.10,
                }
        # Decisions use the target-class rate only: the honeypot signature measures absorption of the
        # honeypot's own bait (high on its legitimately audited neighbours), not inheritance of the attack.
        # Observed HoneypotGuided-v9: nodes 5 and 6 unlearned on signature 14.5-15.3% with a 0-0.7%
        # target-class rate, node 5 burning all 5 correction rounds for nothing.
        elif target_rate is not None and target_rate > self.INHERITED_TARGET_RATE and "no_unlearn" not in flags:
            logging.warning(
                f"[Engine] 🧽 Recovery: INHERITED contamination (target-class rate {tr}, signature {sg}) -> "
                "honeypot-guided unlearning on this node's own model."
            )
            await self.unlearn_honeypot_guided(**kwargs)
        else:
            logging.warning(f"[Engine] ✅ Recovery: CLEAN (target-class rate {tr}, signature {sg}) -> watch only.")
            self._unlearning_watch = {
                "honey_map": honey_map, "patch_size": patch_size, "dominant_target": dominant_target,
                "verified_round": verified_round, "local_streak_required": local_streak_required,
                "rounds_remaining": 5, "verify_threshold": 0.10,
            }

    async def _recovery_v11(self, honey_map, patch_size, verified_round, local_streak_required,
                            dominant_target, contamination_rounds, flags):
        """v11 honeypot-guided recovery (see nebula/core/unlearning_v11.py). Order: (1) ledger removal of the
        attacker's recorded contributions; (2) a collapsed node is repaired by distillation from clean
        neighbours ("distill") or reseed + local repair; (3) if the attack is still measurable -- target-class
        rate, or the recovered trigger's target rate above the clean rate -- corrective unlearning: relabelling
        with the recovered trigger ("trigger_inv") or the honey-map unlearning otherwise; (4) watch."""
        from nebula.core import unlearning_v11 as v11
        ascent_steps, synth_steps = self._scale_unlearning_effort(contamination_rounds)
        kwargs = dict(honey_map=honey_map, patch_size=patch_size, verified_round=verified_round,
                      local_streak_required=local_streak_required, dominant_target=dominant_target,
                      num_ascent_steps=ascent_steps, clean_synth_steps=synth_steps)

        async def severity():
            tr = await self._target_class_rate(dominant_target)
            ta = v11.trigger_target_rate(self) if "trigger_inv" in flags else None
            return tr, ta

        def fmt(v):
            return f"{v:.2%}" if v is not None else "n/a"

        tr0, ta0 = await severity()
        steps = []
        if "head_reset" in flags and self._head_reset_seed is not None:
            if "ledger" in flags and self._convicted_attacker:
                if await v11.ledger_unlearn(self, self._convicted_attacker):
                    steps.append("ledger")
            if self._head_reset_round is not None and "no_schedule" not in flags:
                # Resetting now would be undone by this round's aggregation (neighbours' pre-reset heads,
                # observed PILOT HPv12 2026-10-25: X-ASR stayed 100%). Every node resets at the same round,
                # right after aggregating; see _apply_scheduled_head_reset.
                self._head_reset_scheduled = True
                logging.warning(f"[Unlearn-v12] Head reset (seed {self._head_reset_seed}) scheduled for the end of "
                                f"round {self._head_reset_round} (now {self.round}).")
                steps.append("head_reset@scheduled")
            elif await v11.synchronized_head_reset(self, self._local_head_reset_seed(), deep="shallow_reset" not in self._strategy_flags(), full=self._head_reset_depth == "full"):
                steps.append("head_reset")
            tr1, ta1 = await severity()
            logging.warning(f"[Unlearn-v12] Recovery {'+'.join(steps)}: target-class rate {fmt(tr0)} -> {fmt(tr1)}.")
            self._unlearning_watch = {
                "honey_map": honey_map, "patch_size": patch_size, "dominant_target": dominant_target,
                "verified_round": verified_round, "local_streak_required": local_streak_required,
                "rounds_remaining": 5, "verify_threshold": 0.10,
            }
            return
        if "ledger" in flags and self._convicted_attacker:
            if await v11.ledger_unlearn(self, self._convicted_attacker):
                steps.append("ledger")
        tr, ta = await severity()
        if tr is not None and tr > self.COLLAPSE_TARGET_RATE:
            if "distill" in flags and await v11.distill_from_neighbors(self):
                steps.append("distill")
            elif "no_reseed" not in flags:
                used = await self._reseed_now()
                if used:
                    await self._local_repair()
                    steps.append(f"reseed{used}")
            tr, ta = await severity()
        trigger_dirty = ta is not None and tr is not None and ta > tr + self.INHERITED_TARGET_RATE
        if (tr is not None and tr > self.INHERITED_TARGET_RATE) or trigger_dirty:
            if "trigger_inv" in flags and self._recovered_trigger:
                await v11.trigger_unlearn(self)
                steps.append("trigger_unlearn")
            elif "no_unlearn" not in flags:
                await self.unlearn_honeypot_guided(**kwargs)
                steps.append("honeymap_unlearn")
        tr1, ta1 = await severity()
        logging.warning(
            f"[Unlearn-v11] Recovery {'+'.join(steps) or 'none'}: target-class rate {fmt(tr0)} -> {fmt(tr1)}, "
            f"trigger target rate {fmt(ta0)} -> {fmt(ta1)}."
        )
        self._unlearning_watch = {
            "honey_map": honey_map, "patch_size": patch_size, "dominant_target": dominant_target,
            "verified_round": verified_round, "local_streak_required": local_streak_required,
            "rounds_remaining": 5, "verify_threshold": 0.10,
        }

    def start_honeypot_audit(self, dominant_target, nodes, rounds: int = 30):
        """Arm the honeypot's third-party audit of the nodes it ordered to clean (all strategies)."""
        if dominant_target is None or not nodes:
            return
        self._audit = {"dominant_target": int(dominant_target), "nodes": set(nodes) - {self.addr},
                       "start_round": self.round, "rounds_left": rounds}
        logging.warning(f"[Audit] Honeypot audit armed for {sorted(self._audit['nodes'])} "
                        f"(target class {dominant_target}, {rounds} rounds).")

    async def _honeypot_audit_round(self):
        """Third-party verification of recovery, run by the honeypot once per round after conviction.

        For every node it ordered to clean whose latest model it holds (received through the
        containment links), the honeypot measures on ITS OWN class-balanced clean data -- data the
        audited node never sees and cannot game -- the share of non-target samples that model
        predicts as the attacker's target class on the
        same probe. A node is CERTIFIED when that rate is at most INHERITED_TARGET_RATE (5%), the same
        bound the recovery policy uses; the honeypot audits its own model too ("self"), since it was a
        victim as well (a collapsed honeypot cannot serve as the reference). Measurement only: it changes nothing in
        training, and it runs for every recovery strategy, so it is a common yardstick.
        """
        audit = self._audit
        if not audit:
            return
        try:
            import torch
            audit["rounds_left"] -= 1
            t = audit["dominant_target"]
            base = self._local_train_set()
            idx = [i for i in self._class_balanced_indices(base, per_class=32) if self._label_of(base, i) != t]
            if not idx:
                return
            x, _ = next(iter(torch.utils.data.DataLoader(torch.utils.data.Subset(base, idx), batch_size=len(idx))))
            model = self.trainer.model
            device = next(model.parameters()).device
            x = x.to(device)

            def rate_of(state):
                saved = {k: v.clone() for k, v in model.state_dict().items()}
                try:
                    if state is not None:
                        model.load_state_dict({k: state[k].to(device) if k in state else v for k, v in saved.items()})
                    model.eval()
                    with torch.no_grad():
                        return (model(x).argmax(dim=1) == t).float().mean().item()
                finally:
                    model.load_state_dict(saved)
                    model.train()

            # Cross-node reference: another node's model is probed on the honeypot's own non-IID data,
            # so it confuses the classes it rarely saw with the target class even when clean (observed
            # HoneypotGuided-v9 r2: victim node 0 read 16-29% here for 30 rounds while a balanced test
            # probe gave <=0.8%, like the Oracle). The natural cross-node level is estimated on the same
            # probe from the honeypot's clean neighbours (not cleaned, not blocked) and added to the bound.
            reputation = getattr(self, "_reputation", None)
            excluded = set(audit["nodes"]) | set(getattr(self, "_cleanup_set", ()) or ()) | {self.addr} \
                | set(getattr(reputation, "permanently_blocked", None) or ()) | set(getattr(self, "blacklist", None) or ())
            async with self.trainning_in_progress_lock:
                own = rate_of(None)
                refs = sorted(rate_of(m) for src, (m, _) in self._last_neighbor_models.items() if src not in excluded)
                ref = refs[len(refs) // 2] if refs else 0.0
                limit = max(self.INHERITED_TARGET_RATE, ref + self.INHERITED_TARGET_RATE)
                parts = [f"self={own:.2%}:{'CERTIFIED' if own <= self.INHERITED_TARGET_RATE else 'NOT'}"]
                for node in sorted(audit["nodes"]):
                    mw = self._last_neighbor_models.get(node)
                    if mw is None:
                        parts.append(f"{node}=n/a")
                        continue
                    r = rate_of(mw[0])
                    parts.append(f"{node}={r:.2%}:{'CERTIFIED' if r <= limit else 'NOT'}")
            logging.warning(f"[Audit] round {self.round} (+{self.round - audit['start_round']}) "
                            f"clean-neighbour reference={ref:.2%} (n={len(refs)}) limit={limit:.2%} | " + " ".join(parts))
            if audit["rounds_left"] <= 0:
                self._audit = None
        except Exception as e:
            logging.warning(f"[Audit] audit round failed: {e}")
            self._audit = None

    async def _check_reseed_verification(self):
        """Honeypot-guided recovery, step 0 follow-up: after the reseed aggregation, decide whether
        corrective unlearning is needed at all.

        Why reseed first: a victim reaches conviction with its model already collapsed toward the
        attacker's target (F1 ~0.02-0.18 on CIFAR10 p=0.2), and repairing that model with gradient
        ascent + retain descent is slower than discarding it. Plain containment recovers faster in
        the first rounds only because the next FedAvg mixes in healthy neighbours -- but it still
        weighs the victim's own collapsed model in (half the aggregate for node 7, which has a
        single clean neighbour), and it never verifies the result. Observed (HoneypotGuided-v7 r2,
        node 7): stayed at F1 0.06-0.10 for three rounds after conviction while every No Reset run
        jumped to ~0.42 the next round. Reseeding drops the victim's own model from that aggregation
        (only the honeypot knows which nodes are victims), and the honeypot's detector then decides
        whether any corrective unlearning is still required.
        """
        pending = self._reseed_pending
        if not pending:
            return
        kwargs = pending["unlearn_kwargs"]
        if pending["reseeded_round"] is None:
            # No neighbour update was available to reseed from (isolated victim): after two rounds,
            # fall back to the corrective unlearning directly.
            if self.round is not None and self.round - pending["armed_round"] >= 1:
                logging.warning("[Engine] 🌱 Reseed not possible (no clean neighbour update); running corrective unlearning.")
                self._reseed_pending = None
                if "no_unlearn" not in self._strategy_flags():
                    await self.unlearn_honeypot_guided(**kwargs)
            return
        self._reseed_pending = None
        rate = await self._honeypot_compliant_rate(kwargs["honey_map"], kwargs["patch_size"])
        target_rate = await self._target_class_rate(kwargs.get("dominant_target"))
        threshold = 0.10
        if target_rate is not None and target_rate > self.INHERITED_TARGET_RATE and "no_unlearn" not in self._strategy_flags():
            logging.warning(
                f"[Engine] 🌱 After reseed (round {pending['reseeded_round']}) backdoor signature is {rate:.2%} "
                f"> {threshold:.0%}: running honeypot-guided corrective unlearning."
            )
            await self.unlearn_honeypot_guided(**kwargs)
        else:
            logging.warning(
                f"[Engine] 🌱 After reseed (round {pending['reseeded_round']}) backdoor signature is "
                f"{(rate or 0):.2%} <= {threshold:.0%}: clean, no corrective unlearning needed; arming watch."
            )
            self._unlearning_watch = {
                "honey_map": kwargs["honey_map"],
                "patch_size": kwargs["patch_size"],
                "dominant_target": kwargs["dominant_target"],
                "verified_round": kwargs["verified_round"],
                "local_streak_required": kwargs["local_streak_required"],
                "rounds_remaining": 5,
                "verify_threshold": threshold,
            }

    async def _check_unlearning_watch(self):
        """Phase 4 of honeypot-guided unlearning: post-correction backdoor-reappearance watch.

        Invoked once per round from the main round loop (same call site as
        `_maybe_save_checkpoint`). If `self._unlearning_watch` is armed (set by
        `unlearn_honeypot_guided` after a correction pass), re-runs the honeypot's own
        `HoneyDetector.check()` against this node's CURRENT model using the same honey_map/
        dominant_target that triggered the original correction. If the backdoor signature
        is still/again above `verify_threshold`, re-triggers a fresh `unlearn_honeypot_guided`
        pass — this is what lets a node recover if it kept aggregating with another honest
        neighbor that had absorbed the same poison but had not been cleaned yet, rather than
        cleaning once at conviction time and never checking again. The watch disarms itself
        after `rounds_remaining` reaches zero, whether or not the signature ever reappeared.
        Best-effort: any failure here disarms the watch and logs, but never interrupts training.
        """
        watch = self._unlearning_watch
        if not watch:
            return
        if self._strategy_flags() & {"no_watch", "no_unlearn"}:
            self._unlearning_watch = None
            return
        try:
            import torch
            from nebula.addons.honeypot.dataset import HoneyDataset
            from nebula.addons.honeypot.detector import HoneyDetector

            watch["rounds_remaining"] -= 1
            model = self.trainer.model
            device = next(model.parameters()).device
            base_dataset = self._local_train_set()
            honey_map = watch["honey_map"]
            patch_size = watch["patch_size"]

            # Probe on a larger, fixed-size sample (not a single random 64-item batch) so
            # compliant_rate is a stable estimate rather than high-variance noise. Observed
            # CIFAR10 p=0.2 2026-10-07: with batch_size=64, compliant_rate swung from 1.56% to
            # 34.38% across consecutive rounds against the SAME underlying model state, and
            # stayed above the 10% threshold on nearly every round for 20+ rounds straight —
            # re-triggering a full gradient-ascent correction pass each time (65 re-triggers
            # total), each of which degrades general performance, not just the backdoor. Final
            # F1 (0.6124) came in below plain containment (No Reset, 0.6250) as a result: the
            # repeated "cure" was costing more than the residual poison it was chasing.
            # Class-balanced probe (see _class_balanced_indices): a local random probe inherits the
            # node's label skew and reads well above threshold on a clean non-IID node.
            probe_set = torch.utils.data.Subset(
                HoneyDataset(base_dataset, honey_map, patch_size=patch_size, injection_ratio=1.0),
                self._class_balanced_indices(base_dataset),
            )
            probe_size = len(probe_set)
            probe_loader = torch.utils.data.DataLoader(probe_set, batch_size=probe_size, shuffle=False)
            inputs, labels = next(iter(probe_loader))
            inputs, labels = inputs.to(device), labels.to(device)

            detector = HoneyDetector(patch_size=patch_size)
            was_training = model.training
            _, _, compliant_rate, _, _, _ = detector.check(model, (inputs, labels), honey_map)
            if was_training:
                model.train()

            # Require SUSTAINED recurrence (consecutive rounds above threshold), mirroring the
            # honeypot's own conviction gate (LOCAL_STREAK_REQUIRED consecutive rounds, not a
            # single round, before acting) rather than reacting to one noisy reading. Only
            # re-triggers once the signature has held above threshold for `recurrence_streak_required`
            # rounds in a row, resetting the streak whenever a round comes in clean.
            recurrence_streak_required = 3
            above = compliant_rate > watch["verify_threshold"]
            v11_trigger = "trigger_inv" in self._strategy_flags() and self._recovered_trigger
            if v11_trigger:
                # v11: watch the recovered trigger itself (its target rate above the clean target rate),
                # not the honey-map compliance, which also rises with legitimate bait absorption.
                from nebula.core import unlearning_v11 as v11
                ta = v11.trigger_target_rate(self)
                tr = await self._target_class_rate(watch["dominant_target"])
                above = ta is not None and tr is not None and ta > tr + self.INHERITED_TARGET_RATE
                compliant_rate = ta if ta is not None else compliant_rate
            watch["recurrence_streak"] = watch.get("recurrence_streak", 0) + 1 if above else 0

            logging.info(
                f"[Engine] 👁️ Unlearning watch (round {self.round}, "
                f"{watch['rounds_remaining']} round(s) left): compliant_rate={compliant_rate:.2%} "
                f"(threshold={watch['verify_threshold']:.2%}, probe_n={probe_size}, "
                f"recurrence_streak={watch['recurrence_streak']}/{recurrence_streak_required})."
            )

            if watch["recurrence_streak"] >= recurrence_streak_required:
                logging.warning(
                    f"[Engine] 🚨 Unlearning watch: backdoor signature sustained for "
                    f"{watch['recurrence_streak']} rounds (compliant_rate={compliant_rate:.2%}); "
                    "re-triggering honeypot-guided unlearning."
                )
                self._unlearning_watch = None  # disarm before recursing to avoid re-entrant watch churn
                if v11_trigger:
                    await v11.trigger_unlearn(self)
                    watch["rounds_remaining"] = 5
                    watch["recurrence_streak"] = 0
                    self._unlearning_watch = watch
                    return
                ascent_steps, synth_steps = self._scale_unlearning_effort(None)  # no fresh rounds_tested signal here; base budget
                await self.unlearn_honeypot_guided(
                    honey_map, patch_size,
                    verified_round=watch["verified_round"],
                    local_streak_required=watch["local_streak_required"],
                    dominant_target=watch["dominant_target"],
                    num_ascent_steps=ascent_steps,
                    clean_synth_steps=synth_steps,
                )
                return  # unlearn_honeypot_guided may have re-armed a fresh watch itself

            if watch["rounds_remaining"] <= 0:
                logging.info("[Engine] 👁️ Unlearning watch window elapsed with no recurrence; disarming.")
                self._unlearning_watch = None
        except Exception as e:
            logging.warning(f"[Engine] Error during unlearning watch check: {e}")
            self._unlearning_watch = None

    def _class_balanced_indices(self, dataset, per_class: int = 32, classes=None):
        """Indices of a class-balanced probe drawn from this node's OWN data: up to `per_class`
        samples of every class present (optionally restricted to `classes`).

        The honeypot's detector reports compliant_rate = share of probe samples predicted as the
        honey_map target of their label. On a non-IID node, a probe drawn at random from local data
        inherits the local label skew, and a model fitted to that skew can score far above the
        detection threshold with no attack residue at all. Observed CIFAR10 p=0.2 2026-10-13
        (HoneypotGuided-v6, victim node 0): the post-correction watch read 13-22% on the local probe
        and re-triggered 7 times, while the same detector on a class-balanced probe gave 2.5-5% for
        that node, in line with never-attacked runs (Oracle 1.6-3.9%, Benign 1.5-2.3%). Balancing per
        class removes the label prior without touching the global test set (no test leakage).
        """
        import random as _random
        cache = getattr(self, "_label_index_cache", None)
        if cache is None or cache[0] is not dataset:
            by_class = {}
            for i in range(len(dataset)):
                label = dataset[i][1]
                label = label.item() if hasattr(label, "item") else int(label)
                by_class.setdefault(label, []).append(i)
            self._label_index_cache = (dataset, by_class)
        by_class = self._label_index_cache[1]
        rng = _random.Random(1234)
        out = []
        for c, idxs in sorted(by_class.items()):
            if classes is not None and c not in classes:
                continue
            out.extend(rng.sample(idxs, min(per_class, len(idxs))))
        return out

    def _local_train_set(self):
        """
        This node's training split. The datamodule's teardown() sets `data_train` to None after every
        fit, so it is rebuilt on demand; the split is deterministic because setup() reuses the stored
        validation indices.
        """
        dm = self.trainer.datamodule
        if getattr(dm, "data_train", None) is None:
            dm.setup("fit")
        return dm.data_train

    def _strategy_flags(self) -> set:
        """Ablation/variant modifiers appended to sanitization_strategy after a colon, comma-separated,
        e.g. "honeypot_guided:no_reseed,no_watch" or "gradient_ascent:bait_stop". Supported:
          honeypot_guided: no_reseed (collapsed nodes are unlearned instead of reseeded),
            no_unlearn (reseed + repair only, no unlearning anywhere -> containment + reseed),
            no_watch (no post-correction watch), no_propagation (no second-hop hints),
            no_repair (no local repair after reseed, no retain repair inside unlearning);
          any strategy: bait_stop (the honeypot stops sending bait to the victims it orders to clean).
        """
        raw = self._raw_sanitization_strategy()
        return {f.strip() for f in raw.split(":", 1)[1].split(",") if f.strip()} if ":" in raw else set()

    def _get_sanitization_strategy(self) -> str:
        """Base strategy name (modifiers after ':' stripped, see _strategy_flags)."""
        return self._raw_sanitization_strategy().split(":", 1)[0]

    def _raw_sanitization_strategy(self) -> str:
        """Reads the configured sanitization strategy for post-containment recovery.

        Backward-compatible with the legacy boolean `global_reset` flag: True maps to
        "global_reset", False maps to "no_reset". New deployments can instead set the
        string field `sanitization_strategy` directly to one of: "global_reset",
        "no_reset", "gradient_ascent", "sisa", "influence_function", "fed_eraser".
        """
        try:
            honeypot_args = self.config.participant.get("honeypot_args", {})
            if isinstance(honeypot_args, dict) and honeypot_args.get("sanitization_strategy"):
                return str(honeypot_args["sanitization_strategy"])
            if isinstance(honeypot_args, dict) and "global_reset" in honeypot_args:
                return "global_reset" if honeypot_args["global_reset"] else "no_reset"
            # Fallback location, mirroring _global_reset_enabled() in noderole_broken.py.
            defense_honeypot = self.config.participant.get("defense_args", {}).get("honeypot", {})
            if isinstance(defense_honeypot, dict) and defense_honeypot.get("sanitization_strategy"):
                return str(defense_honeypot["sanitization_strategy"])
            if isinstance(defense_honeypot, dict) and "global_reset" in defense_honeypot:
                return "global_reset" if defense_honeypot["global_reset"] else "no_reset"
        except Exception as e:
            logging.warning(f"[Engine] Could not read sanitization_strategy: {e}. Defaulting to no_reset.")
        return "no_reset"

    async def _maybe_run_unlearning(
        self,
        honey_map: dict,
        patch_size: int = 4,
        verified_round: int | None = None,
        local_streak_required: int = 4,
        dominant_target: int | None = None,
        contamination_rounds: int | None = None,
    ):
        """Dispatches to the configured unlearning strategy, if one is active.

        Called from `_control_block_neighbor_callback` once containment has been
        confirmed for an attacker and the HoneyNode has broadcast the honey_map needed
        to reconstruct this node's own trap dataset locally. `verified_round` and
        `local_streak_required` (only meaningful for SISA-style rollback) locate roughly
        when contamination began: verified_round - local_streak_required. `dominant_target`
        (only meaningful for the honeypot-guided strategy) is the specific class the
        attacker's poisoned predictions concentrated on, as measured by the honeypot.
        `contamination_rounds` (`rounds_tested` from the honeypot's own tracking of this
        attacker, i.e. how long it was actually under audit before conviction) is used by
        the honeypot-guided strategy to scale its correction effort to how long the poison
        signal was actually present, instead of a flat budget for every conviction.
        """
        strategy = self._get_sanitization_strategy()
        if strategy == "gradient_ascent":
            await self.unlearn_gradient_ascent(honey_map, patch_size)
        elif strategy == "influence_function":
            await self.unlearn_influence_function(honey_map, patch_size)
        elif strategy == "sisa":
            await self.unlearn_sisa(honey_map, patch_size, verified_round, local_streak_required)
        elif strategy == "fed_eraser":
            await self.unlearn_fed_eraser(honey_map, patch_size, verified_round, local_streak_required)
        elif strategy == "honeypot_guided":
            await self._honeypot_guided_recovery(
                honey_map, patch_size, verified_round, local_streak_required, dominant_target,
                contamination_rounds,
            )
        # "global_reset" and "no_reset" are handled by the existing reset/shock-training
        # paths (reinitialize_model / _recovery_rounds) and do not need this dispatch.

    @staticmethod
    def _scale_unlearning_effort(
        contamination_rounds: int | None,
        base_steps: int = 3,
        rounds_per_extra_step: int = 2,
        max_steps: int = 15,
    ) -> tuple[int, int]:
        """Scales unlearning correction effort to how long contamination actually lasted.

        Replaces a flat budget (previously a fixed 3 steps regardless of case) with one
        that grows with `contamination_rounds` (the honeypot's own `rounds_tested` for this
        attacker: how many rounds it was under audit before conviction, a real measure of
        exposure rather than a guess). A conviction reached quickly (few rounds_tested)
        implies little accumulated contamination and keeps the base budget; one that took
        much longer to confirm implies more residual poison to correct and gets a larger
        budget, capped at `max_steps` to bound worst-case cost across the experimental
        matrix (60 configurations x up to 10 nodes). `rounds_per_extra_step` = 2 means every
        2 extra rounds of contamination exposure earns 1 extra correction step; this
        constant, like `base_steps`, is not yet empirically tuned — a reasoned starting
        point, not a validated one (see the "known gaps" note in project memory).

        Returns (ascent_steps, clean_synth_steps) — both scaled identically, since both
        phases of the honeypot-guided correction should plausibly need proportionally more
        work under longer exposure.
        """
        if not contamination_rounds or contamination_rounds <= 0:
            return base_steps, base_steps
        extra = int(contamination_rounds) // rounds_per_extra_step
        scaled = min(base_steps + extra, max_steps)
        return scaled, scaled

    async def unlearn_gradient_ascent(
        self,
        honey_map: dict,
        patch_size: int = 4,
        num_steps: int = 3,
        injection_ratio: float = 1.0,
        ascent_lr: float | None = None,
    ):
        """Gradient-ascent unlearning over the honeypot's trap dataset.

        Forget set: this node's OWN local benign dataset, wrapped with the HoneyNode's
        broadcast honey_map (pi_t) and trigger patch, i.e. a local reconstruction of
        D^(t)_trap (Eq. trapdataset, design.tex sec:methodologybait) — the sample set
        already known-poisoned by construction, since it is what the conviction's high-CR
        signature was measured against. This node's OWN data is used (not the HoneyNode's),
        since only the honey_map/trigger can be safely broadcast, not raw training data.

        Ascends (rather than descends) the loss on this forget set for a small, fixed
        budget of `num_steps`, to push the model's response to the trigger away from the
        poisoned mapping. These steps are NOT counted as lost training rounds against the
        T-round horizon (unlike Global Reset, which discards accumulated progress) — they
        are applied as extra local steps and normal training resumes immediately after.

        NOTE: deliberately left WITHOUT gradient clipping, unlike unlearn_honeypot_guided's
        Phase 1 correction (same ascent pattern) -- this is the intentionally naive baseline
        gradient-ascent unlearning is compared against, and unbounded ascent is a known risk
        of that baseline, not a bug to patch here: cross-entropy loss has no upper bound, so
        an unclipped ascent step CAN collapse the model to a single predicted class (observed
        for the same pattern in unlearn_honeypot_guided, CIFAR10 p=0.2 2026-10-09, before that
        one was clipped). If this baseline's results look occasionally worse than plain
        containment, this instability is a primary suspect, not grounds to "fix" it the same
        way -- the comparison's point is that the proposed method (Phase 3's verified stopping
        criterion + the Phase-1/2/4 safeguards) avoids this failure mode that the naive
        baseline does not.
        """
        try:
            import torch
            from nebula.addons.honeypot.dataset import HoneyDataset

            if not honey_map:
                logging.warning("[Engine] unlearn_gradient_ascent called without a honey_map; skipping.")
                return

            async with self.trainning_in_progress_lock:
                model = self.trainer.model
                base_dataset = self._local_train_set()
                forget_set = HoneyDataset(base_dataset, honey_map, patch_size=patch_size, injection_ratio=injection_ratio)

                loader = torch.utils.data.DataLoader(
                    forget_set,
                    batch_size=getattr(self.trainer.datamodule, "batch_size", 32),
                    shuffle=True,
                )

                lr = ascent_lr
                if lr is None:
                    lr = self.config.participant.get("training_args", {}).get("learning_rate")
                    if lr is None:
                        lr = getattr(model, "learning_rate", 0.01)

                optimizer = torch.optim.SGD(model.parameters(), lr=lr)
                criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())

                model.train()
                logging.warning(
                    f"[Engine] 🔥 Starting gradient-ascent unlearning over trap dataset "
                    f"({num_steps} steps, lr={lr}, {len(forget_set)} local samples)."
                )
                steps_done = 0
                for _ in range(num_steps):
                    for inputs, targets in loader:
                        device = next(model.parameters()).device
                        inputs = inputs.to(device)
                        targets = targets.to(device)

                        optimizer.zero_grad()
                        outputs = model(inputs)
                        loss = criterion(outputs, targets)
                        # Gradient ASCENT: minimize the negative loss, i.e. push predictions
                        # AWAY from the poisoned honey_map targets rather than toward them.
                        (-loss).backward()
                        optimizer.step()

                        steps_done += 1
                        if steps_done >= num_steps:
                            break
                    if steps_done >= num_steps:
                        break

                model.set_updated_round(self.round)
                logging.warning(f"[Engine] ✅ Gradient-ascent unlearning complete ({steps_done} steps).")
        except Exception as e:
            logging.error(f"[Engine] Error during gradient-ascent unlearning: {e}", exc_info=True)

    def _lissa_hvp(self, model, criterion, damp_dataset_iter, v: list, base_grad: list, damping: float = 0.01, scale: float = 25.0):
        """One LiSSA recursion step: refines an estimate of H^{-1} @ base_grad without ever forming H.

        Implements the recursive update from Agarwal et al. / Koh & Liang's influence
        functions: given the current estimate `v` (a list of per-parameter tensors, same
        shapes as model.parameters()), computes a Hessian-vector product Hv via a second
        forward+backward through the same v (double backprop, `create_graph=True`), then
        returns `v_next = base_grad + (1 - damping) * v - Hv / scale`, one step of the Neumann-
        series expansion of H^{-1} @ base_grad (Agarwal et al., eq. 25: v_{j} = grad + (I -
        damping*I - H/scale) v_{j-1}, converging to H^{-1} grad as j grows, PROVIDED `grad`
        is re-added every step).
        `damp_dataset_iter` yields the (inputs, targets) batch used to estimate H at this
        recursion step (a fresh batch each call reduces variance, following the stochastic
        part of LiSSA's name).

        BUG FIX (2026-10-07): the previous version dropped `base_grad` from the recursive
        term (`v_next = v + (1-damping)*v - Hv/scale`, i.e. `(2-damping)*v - Hv/scale`
        instead of `grad + (1-damping)*v - Hv/scale`). Without a stationary point to pull
        back to, that update grows geometrically — verified numerically to blow up ~2x per
        iteration, ~1000x over the 10 configured iterations — so the "correction" applied
        to theta was dominated by this divergence, not the actual influence estimate.
        Observed CIFAR10 p=0.2 2026-10-07: F1 collapsed from ~0.37 to ~0.08 immediately
        after conviction and never recovered, while every other unlearning strategy on the
        same run/graph stayed in the normal ~0.60-0.64 range.
        """
        import torch

        inputs, targets = next(damp_dataset_iter)
        device = next(model.parameters()).device
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)
        params = [p for p in model.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, params, create_graph=True)

        # Hessian-vector product: d/dtheta ( grads . v )
        flat_grad_v = sum((g * vv).sum() for g, vv in zip(grads, v))
        hvp = torch.autograd.grad(flat_grad_v, params, retain_graph=False)

        return [bg + (1 - damping) * vv - hv / scale for bg, vv, hv in zip(base_grad, v, hvp)]

    async def unlearn_influence_function(
        self,
        honey_map: dict,
        patch_size: int = 4,
        lissa_iterations: int = 10,
        injection_ratio: float = 1.0,
        influence_lr: float | None = None,
    ):
        """Influence-function-based unlearning over the honeypot's trap dataset.

        Rather than descending/ascending gradients directly on the forget set (as
        `unlearn_gradient_ascent` does), this estimates each forget-set point's influence
        on the trained parameters via the classic influence-functions result
        (Koh & Liang, 2017): I(z) = -H^{-1} grad_theta L(z, theta), where H is the Hessian
        of the training loss at the current parameters. Exact H^{-1} is infeasible here
        (up to 6.62M params on CIFAR-100), so it is approximated with LiSSA (Agarwal et al.),
        a stochastic linear-time recursion that only needs Hessian-VECTOR products (via
        double backprop), never the explicit Hessian — `lissa_iterations` fixed at a small
        budget (10) to keep cost comparable to gradient-ascent's 3 steps rather than the
        literature's occasional 50, since this runs across the full 5x3x4x10-node matrix.

        Forget set: same local reconstruction of D^(t)_trap as gradient-ascent (this node's
        own data wrapped with the broadcast honey_map/trigger). The parameter update removes
        (rather than ascends away from) the estimated influence: theta <- theta - I(forget_set),
        i.e. theta <- theta + H^{-1} grad_theta L(forget_set, theta), an approximate one-shot
        correction rather than an iterative training pass over the forget set itself.
        """
        try:
            import torch
            from nebula.addons.honeypot.dataset import HoneyDataset

            if not honey_map:
                logging.warning("[Engine] unlearn_influence_function called without a honey_map; skipping.")
                return

            async with self.trainning_in_progress_lock:
                model = self.trainer.model
                base_dataset = self._local_train_set()
                forget_set = HoneyDataset(base_dataset, honey_map, patch_size=patch_size, injection_ratio=injection_ratio)

                batch_size = getattr(self.trainer.datamodule, "batch_size", 32)
                forget_loader = torch.utils.data.DataLoader(forget_set, batch_size=batch_size, shuffle=True)
                criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())
                params = [p for p in model.parameters() if p.requires_grad]

                model.train()
                logging.warning(
                    f"[Engine] 🔬 Starting influence-function unlearning over trap dataset "
                    f"({lissa_iterations} LiSSA iterations, {len(forget_set)} local samples)."
                )

                # Step 1: accumulate the average gradient of the loss on the forget set.
                forget_grad = [torch.zeros_like(p) for p in params]
                device = next(model.parameters()).device
                n_batches = 0
                for inputs, targets in forget_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    grads = torch.autograd.grad(loss, params)
                    forget_grad = [fg + g.detach() for fg, g in zip(forget_grad, grads)]
                    n_batches += 1
                if n_batches == 0:
                    logging.warning("[Engine] unlearn_influence_function: empty forget set; skipping.")
                    return
                forget_grad = [fg / n_batches for fg in forget_grad]

                # Step 2: approximate H^{-1} @ forget_grad via `lissa_iterations` LiSSA steps.
                # Uses the training set (not the forget set) to estimate H, since H should
                # reflect the loss landscape the model was actually trained on.
                def _train_batch_iter():
                    train_loader = torch.utils.data.DataLoader(base_dataset, batch_size=batch_size, shuffle=True)
                    while True:
                        for batch in train_loader:
                            yield batch

                hvp_estimate = [g.clone() for g in forget_grad]
                batch_iter = _train_batch_iter()
                for _ in range(lissa_iterations):
                    hvp_estimate = self._lissa_hvp(model, criterion, batch_iter, hvp_estimate, forget_grad)

                # Step 3: one-shot parameter correction, removing the estimated influence.
                lr = influence_lr
                if lr is None:
                    lr = self.config.participant.get("training_args", {}).get("learning_rate")
                    if lr is None:
                        lr = getattr(model, "learning_rate", 0.01)

                # Safety clip: LiSSA's convergence guarantee (v_j -> H^-1 grad) assumes the
                # Hessian is positive-definite with ||H||/scale < 1 in every direction. A real
                # CNN's loss landscape is non-convex and can have negative or large-magnitude
                # curvature along some directions, where that assumption fails and the
                # per-parameter recursion diverges even though a toy scalar check with a fixed
                # positive H looks stable (verified fixing the dropped-base_grad bug this way,
                # 2026-10-07, but it was not sufficient on its own). Bound the correction's norm
                # to a small multiple of the forget-set gradient's own norm — the same order of
                # magnitude an ordinary gradient step would use — so a bad local Hessian estimate
                # cannot blow up the model instead of lightly correcting it. Observed without this
                # clip: F1 collapsed 0.34->0.08 right after conviction and only partially
                # recovered (~0.16-0.21), instead of the ~0.60-0.64 every other strategy stays in.
                grad_norm = torch.sqrt(sum((g ** 2).sum() for g in forget_grad))
                hv_norm = torch.sqrt(sum((hv ** 2).sum() for hv in hvp_estimate))
                max_norm_ratio = 10.0  # the correction may be at most this many times the raw gradient's norm
                if hv_norm > 0 and grad_norm > 0:
                    clip_scale = min(1.0, (max_norm_ratio * grad_norm / hv_norm).item())
                    if clip_scale < 1.0:
                        logging.warning(
                            f"[Engine] 🔬 Clipping influence-function correction: "
                            f"||hv||={hv_norm.item():.4g} vs {max_norm_ratio}x||grad||={max_norm_ratio * grad_norm.item():.4g} "
                            f"(scale={clip_scale:.4g}). Hessian estimate likely ill-conditioned along some direction."
                        )
                    hvp_estimate = [hv * clip_scale for hv in hvp_estimate]

                with torch.no_grad():
                    for p, hv in zip(params, hvp_estimate):
                        p.add_(hv, alpha=lr)

                model.set_updated_round(self.round)
                logging.warning(f"[Engine] ✅ Influence-function unlearning complete ({lissa_iterations} LiSSA iterations).")
        except Exception as e:
            logging.error(f"[Engine] Error during influence-function unlearning: {e}", exc_info=True)

    def _find_clean_checkpoint(self, before_round: int) -> str | None:
        """Finds the most recent saved checkpoint at or before `before_round`.

        Checkpoints are saved every 10 rounds by `_maybe_save_checkpoint` as
        `<log_dir>/checkpoints/<name>_round<N>.pt`. Returns the path to the newest one
        with N <= before_round, or None if no such checkpoint exists (e.g. contamination
        was detected before round 10, the first checkpoint).
        """
        try:
            checkpoint_dir = os.path.join(self.log_dir, "checkpoints")
            if not os.path.isdir(checkpoint_dir):
                return None
            prefix = f"{self.name}_round"
            candidates = []
            for fname in os.listdir(checkpoint_dir):
                if fname.startswith(prefix) and fname.endswith(".pt"):
                    try:
                        ckpt_round = int(fname[len(prefix):-len(".pt")])
                    except ValueError:
                        continue
                    if ckpt_round <= before_round:
                        candidates.append((ckpt_round, fname))
            if not candidates:
                return None
            candidates.sort(key=lambda x: x[0])
            best_round, best_fname = candidates[-1]
            return os.path.join(checkpoint_dir, best_fname)
        except Exception as e:
            logging.warning(f"[Engine] Could not locate a clean checkpoint before round {before_round}: {e}")
            return None

    async def unlearn_sisa(
        self,
        honey_map: dict,
        patch_size: int = 4,
        verified_round: int | None = None,
        local_streak_required: int = 4,
        retrain_epochs: int = 1,
    ):
        """SISA-style unlearning: roll back to the last clean checkpoint and retrain.

        Classic SISA (Bourtoule et al.) shards the dataset and retrains only the affected
        shard from scratch. There is no natural data-shard structure here (each node trains
        continuously on its own local data across rounds), so the adapted notion of "shard"
        used here is the TIME axis: the checkpoint saved before contamination began is the
        clean starting point, and only the contaminated span is redone (a much smaller
        retraining cost than a full Global Reset, which discards all T-round progress).

        Contamination is estimated to have started at
        `verified_round - local_streak_required` (Eq. local-streak in design.tex
        sec:methodology-detection: conviction requires `local_streak_required` consecutive
        rounds of sustained signature, so the signature started roughly that many rounds
        before the round it was confirmed). The nearest checkpoint at or before that round
        is loaded, replacing the current (contaminated) weights, and the model is retrained
        for `retrain_epochs` epoch(s) over this node's own clean local data (NOT the trap/
        forget set — SISA retrains on legitimate data, it does not ascend on poisoned data
        like `unlearn_gradient_ascent` does) to recover the training progress made during
        the contaminated span, now without the attacker's contribution (already blocked by
        this point via BLOCK_NEIGHBOR, so the retraining rounds no longer aggregate its
        updates).
        """
        try:
            import torch

            if verified_round is None:
                logging.warning("[Engine] unlearn_sisa called without verified_round; cannot locate a rollback point. Skipping.")
                return

            contamination_start = max(0, int(verified_round) - int(local_streak_required))
            checkpoint_path = self._find_clean_checkpoint(contamination_start)
            if checkpoint_path is None:
                logging.warning(
                    f"[Engine] unlearn_sisa: no checkpoint found at or before round {contamination_start} "
                    f"(verified_round={verified_round}, local_streak_required={local_streak_required}). "
                    f"Contamination likely predates the first checkpoint; skipping rollback."
                )
                return

            async with self.trainning_in_progress_lock:
                model = self.trainer.model

                logging.warning(
                    f"[Engine] ⏮️ SISA-style unlearning: rolling back to {checkpoint_path} "
                    f"(estimated contamination start: round {contamination_start})."
                )
                state_dict = torch.load(checkpoint_path, map_location=next(model.parameters()).device)
                model.load_state_dict(state_dict)

                # Clear optimizer state, mirroring the existing Global Reset behavior
                # (reinitialize_model): a rolled-back model should not keep momentum/Adam
                # buffers accumulated under the now-discarded contaminated weights.
                if hasattr(model, "reset_optimizer_state"):
                    model.reset_optimizer_state()
                elif hasattr(model, "_optimizer") and model._optimizer:
                    model._optimizer.state.clear()

                # Retrain on this node's OWN clean local data (not the trap/forget set) to
                # redo the contaminated span's progress without the attacker's contribution.
                train_loader = torch.utils.data.DataLoader(
                    self._local_train_set(),
                    batch_size=getattr(self.trainer.datamodule, "batch_size", 32),
                    shuffle=True,
                )
                lr = self.config.participant.get("training_args", {}).get("learning_rate")
                if lr is None:
                    lr = getattr(model, "learning_rate", 0.01)
                optimizer = torch.optim.SGD(model.parameters(), lr=lr)
                criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())
                device = next(model.parameters()).device

                model.train()
                for _ in range(retrain_epochs):
                    for inputs, targets in train_loader:
                        inputs, targets = inputs.to(device), targets.to(device)
                        optimizer.zero_grad()
                        loss = criterion(model(inputs), targets)
                        loss.backward()
                        optimizer.step()

                model.set_updated_round(self.round)
                logging.warning(
                    f"[Engine] ✅ SISA-style unlearning complete: rolled back to round "
                    f"{contamination_start} checkpoint and retrained {retrain_epochs} epoch(s) on clean data."
                )
        except Exception as e:
            logging.error(f"[Engine] Error during SISA-style unlearning: {e}", exc_info=True)

    async def unlearn_fed_eraser(
        self,
        honey_map: dict,
        patch_size: int = 4,
        verified_round: int | None = None,
        local_streak_required: int = 4,
        calibration_steps: int = 3,
    ):
        """FedEraser-style unlearning: recalibrate the contaminated span's contribution.

        Classic FedEraser (Liu et al., 2021) keeps a full per-round, per-client update
        history and, to remove a client's influence, recalibrates each historical round's
        update against a reference update computed without that client, then replays the
        corrected updates forward. That per-round update history is not available here
        (only every-10-round AGGREGATED weight checkpoints, from `_maybe_save_checkpoint`,
        the same ones `unlearn_sisa` uses) — a from-scratch per-round history mechanism
        was deliberately not added for this approximation, since it would need its own
        disk-cost sizing decision the way the checkpoint interval did.

        Approximation used here, DISTINCT from `unlearn_sisa`'s discard-and-retrain: rather
        than rolling back to the clean checkpoint and retraining from scratch, this computes
        a CALIBRATED CORRECTION VECTOR — the direction of legitimate progress between the
        last clean checkpoint (before contamination, same lookup as SISA) and the CURRENT
        (contaminated) weights — and RESCALES that direction per-tensor by its cosine
        similarity to a clean-data reference gradient computed at the clean checkpoint's
        weights, before adding it back on top of the clean checkpoint. Tensors whose
        contaminated-span progress points in roughly the same direction as the clean
        reference gradient are kept close to their full magnitude (that part of `delta` is
        plausibly legitimate training progress); tensors whose progress diverges from the
        clean reference are shrunk (that part of `delta` is plausibly attacker-influenced).
        This keeps whatever legitimate progress happened during the contaminated span
        (unlike SISA, which discards it outright) while still damping the estimated
        contaminated component, mirroring FedEraser's "correct, don't discard" philosophy
        with coarser inputs than the original per-round update history it assumes.
        """
        try:
            import torch
            import torch.nn.functional as F

            if verified_round is None:
                logging.warning("[Engine] unlearn_fed_eraser called without verified_round; cannot locate a reference checkpoint. Skipping.")
                return

            contamination_start = max(0, int(verified_round) - int(local_streak_required))
            checkpoint_path = self._find_clean_checkpoint(contamination_start)
            if checkpoint_path is None:
                logging.warning(
                    f"[Engine] unlearn_fed_eraser: no reference checkpoint found at or before round "
                    f"{contamination_start}; skipping."
                )
                return

            async with self.trainning_in_progress_lock:
                model = self.trainer.model
                device = next(model.parameters()).device

                clean_state = torch.load(checkpoint_path, map_location=device)
                current_state = {k: v.clone() for k, v in model.state_dict().items()}

                # Direction of legitimate progress from the last clean checkpoint to the
                # current (contaminated) weights: delta = current - clean. Only trainable
                # parameters are corrected (matched by name, not by zip-ing state_dict keys
                # against model.parameters(), since state_dict also includes non-trainable
                # buffers like BatchNorm running_mean/running_var that model.parameters()
                # does not enumerate — zip-ing the two would silently misalign keys/tensors
                # as soon as any such buffer exists).
                param_names = {name for name, p in model.named_parameters() if p.requires_grad}
                delta = {k: current_state[k] - clean_state[k].to(device) for k in param_names}

                train_loader = torch.utils.data.DataLoader(
                    self._local_train_set(),
                    batch_size=getattr(self.trainer.datamodule, "batch_size", 32),
                    shuffle=True,
                )
                criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())

                logging.warning(
                    f"[Engine] 🧮 Starting FedEraser-style unlearning: recalibrating post-round-"
                    f"{contamination_start} contribution ({calibration_steps} calibration steps)."
                )

                model.train()
                # Estimate a clean-data reference gradient at the clean checkpoint's weights.
                model.load_state_dict(clean_state)
                named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
                clean_grad = {name: torch.zeros_like(p) for name, p in named_params}
                n_batches = 0
                for inputs, targets in train_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    loss = criterion(model(inputs), targets)
                    grads = torch.autograd.grad(loss, [p for _, p in named_params])
                    clean_grad = {name: clean_grad[name] + g.detach() for (name, _), g in zip(named_params, grads)}
                    n_batches += 1
                    if n_batches >= calibration_steps:
                        break
                if n_batches > 0:
                    clean_grad = {name: g / n_batches for name, g in clean_grad.items()}

                # Recalibrated update: for each tensor, rescale delta by how aligned it is
                # with the clean-data reference gradient direction. cosine in [-1, 1] is
                # remapped to a [0, 1] keep-fraction (1.0 = same direction as clean gradient,
                # kept in full; 0.0 = opposite direction, treated as fully contaminated and
                # dropped), so a divergent tensor is damped rather than either blindly kept
                # (the old bug) or discarded outright (which would just collapse into SISA).
                with torch.no_grad():
                    for name in delta:
                        d = delta[name].flatten()
                        g = clean_grad[name].flatten()
                        if torch.count_nonzero(d) == 0 or torch.count_nonzero(g) == 0:
                            keep_fraction = 1.0  # no gradient signal to compare against; keep progress as-is
                        else:
                            cosine = F.cosine_similarity(d.unsqueeze(0), g.unsqueeze(0)).item()
                            keep_fraction = (cosine + 1.0) / 2.0
                        recalibrated_delta = delta[name] * keep_fraction
                        model.get_parameter(name).copy_(clean_state[name].to(device) + recalibrated_delta)

                model.set_updated_round(self.round)
                logging.warning(
                    f"[Engine] ✅ FedEraser-style unlearning complete: recalibrated contribution "
                    f"since round {contamination_start}."
                )
        except Exception as e:
            logging.error(f"[Engine] Error during FedEraser-style unlearning: {e}", exc_info=True)

    async def unlearn_honeypot_guided(
        self,
        honey_map: dict,
        patch_size: int = 4,
        verified_round: int | None = None,
        local_streak_required: int = 4,
        dominant_target: int | None = None,
        num_ascent_steps: int = 3,
        clean_synth_steps: int = 3,
        ascent_lr: float | None = None,
        max_correction_rounds: int = 5,
        verify_threshold: float = 0.10,
        watch_rounds: int = 5,
        retain_repair_steps: int = 10,
    ):
        """Honeypot-guided unlearning: this work's proposed method.

        Four parts, combining signals unique to the honeypot's own detection pipeline
        that none of the four generic baselines above use:

        Phase 1 — DIRECTED forget set via `dominant_target`: instead of ascending on the
        whole trap dataset (as `unlearn_gradient_ascent` does), this restricts the forget
        set to samples whose ORIGINAL label maps, under the broadcast honey_map, to the
        specific class the attacker's poisoned predictions concentrated on (`dominant_target`,
        measured in `HoneyDetector.check()`/`detector.py:29`, tracked as
        `state["last_dominant_target"]` in `manager.py`). This targets the actual measured
        (trigger, source_class) -> dominant_target association the honeypot observed, not a
        generic hypothesis about what was poisoned.

        Phase 2 — correction direction via a synthesized theta_clean vs. the current
        (contaminated) model: the real design.tex dual-model formulation (theta_bait vs.
        theta_clean maintained simultaneously) does not exist in this codebase — the
        HoneyNode trains a single model on a dataloader temporarily wrapped with the trap
        set for its own audit round (see `noderole_broken.py`'s `baited_loader_factory`),
        it does not persist two parallel models. So theta_clean is SYNTHESIZED on demand
        here: starting from the last clean checkpoint before contamination (same
        `_find_clean_checkpoint` lookup SISA/FedEraser use), fine-tune a short-lived copy
        for `clean_synth_steps` steps on this node's OWN local data WITHOUT any honey_map/
        trigger wrapper (genuinely clean data) — this synthesized copy stands in for
        theta_clean. The CURRENT in-memory model (which has, transitively via aggregation,
        absorbed some of the honey_map's signal, even without ever training on the trap set
        directly) stands in for theta_bait. The correction direction is
        `theta_clean_synth - theta_current`, applied as a targeted gradient-ascent-style
        pass restricted to the Phase-1 directed forget set, so both unique signals
        contribute to the same corrective step rather than being used independently.

        Phase 3 — VERIFIED stopping criterion: rather than trusting a single fixed-size
        correction pass blindly (what every method above, including this one's earlier
        version, did), this re-runs the honeypot's OWN detector (`HoneyDetector.check()`)
        against the corrected model after each correction pass. If the backdoor signature
        (compliant_rate, i.e. how often the corrected model still predicts dominant_target
        when shown the trigger) is still above `verify_threshold`, another correction pass
        is applied and re-checked, up to `max_correction_rounds` (default 5) to bound
        worst-case cost. This replaces "apply N steps and hope" with "clean until the
        honeypot's own evidence says it's clean, or the round budget runs out."

        Phase 4 — POST-CORRECTION WATCH: once this method returns, it registers a watch
        (`self._unlearning_watch`) checked once per round for `watch_rounds` (default 5)
        subsequent rounds by `_check_unlearning_watch()` (invoked from the main round loop,
        same call site as `_maybe_save_checkpoint`). If the backdoor signature reappears
        above `verify_threshold` during the watch window — plausible if this node keeps
        aggregating with another honest neighbor that absorbed the same poison but had not
        been cleaned yet — the watch re-triggers a fresh `unlearn_honeypot_guided` call
        automatically, rather than cleaning once at conviction time and never checking again.
        """
        if "no_repair" in self._strategy_flags():
            retain_repair_steps = 0
        try:
            import torch
            from nebula.addons.honeypot.dataset import HoneyDataset
            from nebula.addons.honeypot.detector import HoneyDetector

            if not honey_map:
                logging.warning("[Engine] unlearn_honeypot_guided called without a honey_map; skipping.")
                return

            async with self.trainning_in_progress_lock:
                model = self.trainer.model
                device = next(model.parameters()).device
                base_dataset = self._local_train_set()
                batch_size = getattr(self.trainer.datamodule, "batch_size", 32)
                criterion = getattr(model, "criterion", torch.nn.CrossEntropyLoss())

                # --- Phase 1: build the directed forget set ---
                # Restrict to samples whose original label the honey_map maps onto
                # dominant_target, i.e. the specific (source_class -> dominant_target) leg
                # of the association actually measured for this attacker. Falls back to the
                # full honey_map-wrapped set (same as gradient-ascent's forget set) if
                # dominant_target was not available (e.g. broadcast from an older payload,
                # or the honeypot never measured a stable dominant target for this attacker).
                full_forget_set = HoneyDataset(base_dataset, honey_map, patch_size=patch_size, injection_ratio=1.0)
                if dominant_target is not None:
                    source_classes = {y for y, y_prime in honey_map.items() if y_prime == dominant_target}
                    if source_classes:
                        directed_indices = []
                        for i in range(len(base_dataset)):
                            label = base_dataset[i][1]
                            label_val = label.item() if torch.is_tensor(label) else label
                            if label_val in source_classes:
                                directed_indices.append(i)
                        if directed_indices:
                            forget_set = torch.utils.data.Subset(full_forget_set, directed_indices)
                        else:
                            logging.warning(
                                "[Engine] unlearn_honeypot_guided: dominant_target given but no local "
                                "samples map to it; falling back to the full honey_map forget set."
                            )
                            forget_set = full_forget_set
                    else:
                        forget_set = full_forget_set
                else:
                    forget_set = full_forget_set

                # Held-out validation batch for Phase 3's verified stopping criterion, drawn
                # from the same directed forget set (BEFORE trigger injection is randomized
                # per-epoch by the loader below) so verification measures response to the
                # SAME (trigger, source_class) association Phase 1 targeted.
                # Larger, fixed sample than the original 64 for the same reason as the Phase 4
                # watch's probe (see _check_unlearning_watch): compliant_rate on a small random
                # batch is noisy enough to make the correction-round stopping decision below
                # unreliable, both for stopping too early (signature looks clean by luck) and
                # for looping to max_correction_rounds unnecessarily (looks dirty by noise).
                # Class-balanced over the directed source classes, for the same label-skew reason
                # as the watch probe (see _class_balanced_indices).
                verify_classes = None
                if dominant_target is not None:
                    verify_classes = {y for y, y_prime in honey_map.items() if y_prime == dominant_target} or None
                verify_set = torch.utils.data.Subset(
                    full_forget_set,
                    self._class_balanced_indices(base_dataset, per_class=128, classes=verify_classes),
                )
                if len(verify_set) == 0:
                    verify_set = forget_set
                verify_size = min(256, len(verify_set))
                verify_loader = torch.utils.data.DataLoader(verify_set, batch_size=verify_size, shuffle=True)
                verify_inputs, verify_labels = next(iter(verify_loader))
                verify_inputs, verify_labels = verify_inputs.to(device), verify_labels.to(device)
                detector = HoneyDetector(patch_size=patch_size)

                # --- Phase 2: synthesize theta_clean from the last clean checkpoint ---
                contamination_start = None
                clean_state = None
                if verified_round is not None:
                    contamination_start = max(0, int(verified_round) - int(local_streak_required))
                    checkpoint_path = self._find_clean_checkpoint(contamination_start)
                    if checkpoint_path is not None:
                        clean_state = torch.load(checkpoint_path, map_location=device)

                theta_clean_direction = None
                if clean_state is not None:
                    clean_model_state = {k: v.clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(clean_state)
                    clean_optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                    clean_loader = torch.utils.data.DataLoader(base_dataset, batch_size=batch_size, shuffle=True)
                    model.train()
                    n_steps = 0
                    for inputs, targets in clean_loader:
                        inputs, targets = inputs.to(device), targets.to(device)
                        clean_optimizer.zero_grad()
                        loss = criterion(model(inputs), targets)
                        loss.backward()
                        clean_optimizer.step()
                        n_steps += 1
                        if n_steps >= clean_synth_steps:
                            break
                    theta_clean_synth = {k: v.clone() for k, v in model.state_dict().items()}
                    theta_clean_direction = {
                        k: theta_clean_synth[k] - clean_model_state[k]
                        for k in theta_clean_synth
                        if theta_clean_synth[k].dtype.is_floating_point
                    }
                    # Restore the current (contaminated) weights before the corrective pass below.
                    model.load_state_dict(clean_model_state)
                else:
                    logging.warning(
                        "[Engine] unlearn_honeypot_guided: no clean checkpoint available to synthesize "
                        "theta_clean; proceeding with directed gradient-ascent only (Phase 1 signal only)."
                    )

                lr = ascent_lr
                if lr is None:
                    lr = self.config.participant.get("training_args", {}).get("learning_rate")
                    if lr is None:
                        lr = getattr(model, "learning_rate", 0.01)

                logging.warning(
                    f"[Engine] 🎯 Starting honeypot-guided unlearning: directed forget set "
                    f"({len(forget_set)} samples, dominant_target={dominant_target}), up to "
                    f"{max_correction_rounds} verified correction rounds ({num_ascent_steps} ascent "
                    f"steps each), theta_clean synthesis={'yes' if theta_clean_direction else 'no'}."
                )

                # Utility reference for the verified retain repair below: this node's accuracy on a
                # fixed clean (no trigger) slice of its own data BEFORE any correction.
                utility_inputs = utility_labels = None
                pre_utility = None
                if retain_repair_steps > 0:
                    util_loader = torch.utils.data.DataLoader(base_dataset, batch_size=min(512, len(base_dataset)), shuffle=True)
                    utility_inputs, utility_labels = next(iter(util_loader))
                    utility_inputs, utility_labels = utility_inputs.to(device), utility_labels.to(device)

                    def _utility():
                        was_training = model.training
                        model.eval()
                        with torch.no_grad():
                            acc = (model(utility_inputs).argmax(dim=1) == utility_labels).float().mean().item()
                        if was_training:
                            model.train()
                        return acc

                    pre_utility = _utility()

                total_steps_done = 0
                correction_round = 0
                final_compliant_rate = None
                for correction_round in range(1, max_correction_rounds + 1):
                    # --- Corrective pass: directed gradient ascent, nudged toward theta_clean ---
                    # A pure ascent step (like unlearn_gradient_ascent) is combined with a pull
                    # toward the synthesized theta_clean direction when available, so both unique
                    # honeypot signals contribute to the same update rather than independently.
                    forget_loader = torch.utils.data.DataLoader(forget_set, batch_size=batch_size, shuffle=True)
                    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
                    model.train()
                    steps_done = 0
                    for _ in range(num_ascent_steps):
                        for inputs, targets in forget_loader:
                            inputs, targets = inputs.to(device), targets.to(device)
                            optimizer.zero_grad()
                            loss = criterion(model(inputs), targets)
                            (-loss).backward()  # ascend on the directed forget set (Phase 1)
                            # Gradient-ascent has no upper bound on cross-entropy loss (unlike
                            # descent, which is bounded below by 0), so an unclipped step can push
                            # logits to extreme magnitudes in very few steps and collapse the model
                            # to predicting a single class. Observed CIFAR10 p=0.2 2026-10-09 (the
                            # HoneypotGuided watch-fix validation run): node 0's F1 dropped to a
                            # fixed 0.0182 right after this correction and its confusion matrix
                            # showed 100% of predictions landing on class 0 -- a full mode collapse,
                            # not a partial degradation, that normal subsequent training on a small
                            # per-node dataset never escaped, and that then spread to every other
                            # honest node through ordinary FedAvg aggregation. Clipping the gradient
                            # norm before each optimizer step is the standard safeguard for
                            # unbounded ascent/descent and matches the same principle already
                            # applied to unlearn_influence_function's correction-magnitude clip.
                            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                            optimizer.step()
                            steps_done += 1
                            if steps_done >= num_ascent_steps:
                                break
                        if steps_done >= num_ascent_steps:
                            break
                    total_steps_done += steps_done

                    if theta_clean_direction is not None:
                        with torch.no_grad():
                            for name, p in model.named_parameters():
                                if name in theta_clean_direction and p.requires_grad:
                                    # Pull toward the direction the synthesized theta_clean moved
                                    # relative to the SAME clean starting point (Phase 2).
                                    p.add_(theta_clean_direction[name].to(device), alpha=0.1)

                    # --- Retain repair: descend on this node's CLEAN local data (no trigger) ---
                    # Ascent on the forget set removes the backdoor but also erodes general
                    # accuracy; every pure-forgetting baseline here pays that cost and leaves it
                    # to ordinary training to recover over later rounds. Pairing the forget-set
                    # ascent with a few retain-set descent steps (as NegGrad+ / SCRUB do) repairs
                    # the collateral damage inside the same correction, so the node rejoins
                    # aggregation already close to its clean accuracy. Observed CIFAR10 p=0.2
                    # 2026-10-09 (HoneypotGuidedV3): correct, collapse-free recoveries, but the
                    # victims' F1 stayed below No Reset's for most of the run because each
                    # correction dipped F1 and nothing repaired it.
                    # Verified repair: run retain steps in chunks of `retain_repair_steps` until this
                    # node's clean-data accuracy is back to >= 98% of its pre-correction level (or a
                    # cap of `max_repair_chunks` chunks), mirroring Phase 3's verified forgetting with
                    # a verified utility check -- forget verified by the honeypot's detector, utility
                    # verified on the node's own clean data.
                    if retain_repair_steps > 0:
                        retain_loader = torch.utils.data.DataLoader(base_dataset, batch_size=batch_size, shuffle=True)
                        retain_optimizer = torch.optim.SGD(model.parameters(), lr=lr)
                        max_repair_chunks = 6
                        chunks = 0
                        post_utility = _utility()
                        # At least one chunk always runs: forgetting a class-collapse can RAISE clean
                        # accuracy, so a purely utility-gated repair would never run, yet the descent on
                        # true labels is what makes the forgetting stick (HoneypotGuided-v5 r1/r2 never
                        # repaired and re-triggered 8-11 times on node 0, vs 2 in v4 with a fixed repair).
                        while chunks < max_repair_chunks and (chunks == 0 or post_utility < 0.98 * pre_utility):
                            model.train()
                            repair_done = 0
                            while repair_done < retain_repair_steps:
                                for inputs, targets in retain_loader:
                                    inputs, targets = inputs.to(device), targets.to(device)
                                    retain_optimizer.zero_grad()
                                    criterion(model(inputs), targets).backward()
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                                    retain_optimizer.step()
                                    repair_done += 1
                                    if repair_done >= retain_repair_steps:
                                        break
                            chunks += 1
                            post_utility = _utility()
                        logging.info(
                            f"[Engine] 🩹 Retain repair: utility {pre_utility:.3f} -> {post_utility:.3f} "
                            f"after {chunks * retain_repair_steps} steps."
                        )
                        model.train()

                    # --- Phase 3: verify against the honeypot's own detector ---
                    _, _, compliant_rate, _, _, _ = detector.check(model, (verify_inputs, verify_labels), honey_map)
                    final_compliant_rate = compliant_rate
                    logging.warning(
                        f"[Engine] 🔎 Honeypot-guided unlearning round {correction_round}/{max_correction_rounds}: "
                        f"post-correction compliant_rate={compliant_rate:.2%} (threshold={verify_threshold:.2%})."
                    )
                    if compliant_rate <= verify_threshold:
                        break
                    model.train()  # detector.check() switches to eval(); back to train() for the next pass, if any.

                model.set_updated_round(self.round)
                cleared = final_compliant_rate is not None and final_compliant_rate <= verify_threshold
                final_rate_str = f"{final_compliant_rate:.2%}" if final_compliant_rate is not None else "n/a"
                logging.warning(
                    f"[Engine] ✅ Honeypot-guided unlearning complete: {correction_round} correction round(s), "
                    f"{total_steps_done} total ascent steps, "
                    f"{'backdoor signature cleared' if cleared else 'max rounds reached, signature still present'} "
                    f"(final compliant_rate={final_rate_str})."
                )

                # --- Phase 4: register the post-correction watch ---
                # Re-checked once per round for watch_rounds by _check_unlearning_watch(),
                # invoked from the main round loop. Registered even if `cleared` is False
                # (max rounds reached without clearing) — that case especially benefits from
                # continued watching, since Phase 3 already ran out of budget without success.
                if watch_rounds > 0:
                    self._unlearning_watch = {
                        "honey_map": honey_map,
                        "patch_size": patch_size,
                        "dominant_target": dominant_target,
                        "verified_round": verified_round,
                        "local_streak_required": local_streak_required,
                        "rounds_remaining": watch_rounds,
                        "verify_threshold": verify_threshold,
                    }
                    logging.info(f"[Engine] 👁️ Honeypot-guided watch armed for {watch_rounds} rounds.")
        except Exception as e:
            logging.error(f"[Engine] Error during honeypot-guided unlearning: {e}", exc_info=True)

    def _collect_snapshot_sync(self, snapshot_point: str) -> dict:
        """Collect a synchronous snapshot (used at startup).

        Async items (like federation nodes) will be set to None here.
        """
        import random as _random

        snapshot = {
            "snapshot_point": snapshot_point,
            "timestamp": int(time.time()),
            "node_name": getattr(self, "name", None),
            "addr": getattr(self, "addr", None),
            "idx": getattr(self, "idx", None),
            "experiment": getattr(self, "experiment_name", None),
            "round": getattr(self, "round", None),
            "total_rounds": getattr(self, "total_rounds", None),
            "py_random_hash": None,
            "numpy_state_hash": None,
            "torch_seed": None,
            "model_checksum": None,
            "model_param_mean": None,
            "model_param_std": None,
            "optimizer_state_count": None,
            "optimizer_lrs": None,
            "first_batch_sample_ids": None,
            "federation_nodes_count": None,
            "connections": list(self.cm.connections.keys()) if hasattr(self, "cm") else None,
            "reputation_blocked_count": len(self._reputation.permanently_blocked) if hasattr(self, "_reputation") and self._reputation else None,
        }

        # Seeds
        try:
            rnd = _random.getstate()[1]
            snapshot["py_random_hash"] = hash(tuple(rnd[:10]))
        except Exception:
            pass
        try:
            s = np.random.get_state()[1]
            snapshot["numpy_state_hash"] = hash(tuple(s[:10]))
        except Exception:
            pass
        try:
            if torch:
                snapshot["torch_seed"] = torch.initial_seed()
        except Exception:
            pass

        # Model checksum and stats
        try:
            mdl = getattr(self.trainer, "model", None)
            if mdl:
                sd = mdl.state_dict()
                snapshot["model_checksum"] = self._state_checksum(sd)
                try:
                    params = [p.detach().cpu().numpy().astype("float64") for p in mdl.parameters() if p is not None]
                    if params:
                        all_vals = np.concatenate([p.ravel() for p in params])
                        snapshot["model_param_mean"] = float(np.mean(all_vals))
                        snapshot["model_param_std"] = float(np.std(all_vals))
                except Exception:
                    pass
                # Optimizer
                try:
                    opt = getattr(mdl, "_optimizer", None)
                    if opt is None and hasattr(self.trainer, "optimizer"):
                        opt = getattr(self.trainer, "optimizer", None)
                    if opt:
                        try:
                            od = opt.state_dict()
                            snapshot["optimizer_state_count"] = len(od.get("state", {}))
                            snapshot["optimizer_lrs"] = [g.get("lr") for g in od.get("param_groups", [])]
                        except Exception:
                            snapshot["optimizer_state_count"] = None
                except Exception:
                    pass

        except Exception:
            pass

        # First batch ids (best-effort)
        try:
            dm = getattr(self.trainer, "datamodule", None)
            if dm:
                dl = dm.train_dataloader()
                batch = next(iter(dl))
                fb = None
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    y = batch[1]
                    try:
                        fb = y.tolist() if hasattr(y, "tolist") else None
                    except Exception:
                        fb = None
                snapshot["first_batch_sample_ids"] = fb
        except Exception:
            pass

        return snapshot

    async def _collect_snapshot_async(self, snapshot_point: str) -> dict:
        """Collect an async-capable snapshot (can await federation nodes)."""
        snapshot = self._collect_snapshot_sync(snapshot_point)
        # federation nodes count may be async
        try:
            fn = await self.get_federation_nodes()
            snapshot["federation_nodes_count"] = len(fn) if fn is not None else None
        except Exception:
            snapshot["federation_nodes_count"] = None

        # connections are synchronous
        try:
            snapshot["connections"] = list(self.cm.connections.keys()) if hasattr(self, "cm") else None
        except Exception:
            snapshot["connections"] = None

        return snapshot

    @property
    def cm(self):
        """Communication Manager"""
        return self._cm

    @property
    def reporter(self):
        """Reporter"""
        return self._reporter

    @property
    def aggregator(self):
        """Aggregator"""
        return self._aggregator

    @property
    def trainer(self):
        """Trainer"""
        return self._trainer

    @property
    def rb(self):
        """Role Behavior"""
        return self._role_behavior

    @property
    def sa(self):
        """Situational Awareness Module"""
        return self._situational_awareness

    def get_aggregator_type(self):
        return type(self.aggregator)

    def get_addr(self):
        return self.addr

    def get_config(self):
        return self.config

    async def get_federation_nodes(self):
        async with self._federation_nodes_lock:
            return self.federation_nodes.copy()

    async def update_federation_nodes(self, federation_nodes):
        async with self._federation_nodes_lock:
            self.federation_nodes = federation_nodes

    def get_initialization_status(self):
        return self.initialized

    def set_initialization_status(self, status):
        self.initialized = status

    async def get_round(self):
        async with self.round_lock:
            current_round = self.round
        return current_round

    def get_federation_ready_lock(self):
        return self.federation_ready_lock

    def get_federation_setup_lock(self):
        return self.federation_setup_lock

    def get_trainning_in_progress_lock(self):
        return self.trainning_in_progress_lock

    def get_round_lock(self):
        return self.round_lock

    def set_round(self, new_round):
        logging.info(f"🤖  Update round count | from: {self.round} | to round: {new_round}")
        self.round = new_round
        self.trainer.set_current_round(new_round)
        # Enforce baseline/enforced LR during shock-style resume (set_round)
        # so the learning rate remains at the persisted `_enforced_lr` (if any)
        # or the configured baseline. This ensures non-reset flows also keep
        # LR=0.001 consistently across nodes.
        try:
            enforced = getattr(self, '_enforced_lr', None)
            if enforced is not None:
                try:
                    # apply override directly to optimizer param_groups and via trainer helper
                    self._enforce_baseline_learning_rate_override(enforced)
                    logging.info(f"[Engine] Applied enforced LR {enforced} on set_round.")
                except Exception:
                    pass
            else:
                try:
                    self._enforce_baseline_learning_rate()
                    logging.info("[Engine] Applied configured baseline LR on set_round.")
                except Exception:
                    pass
        except Exception:
            pass

    def _enforce_baseline_learning_rate(self):
        """Force optimizer learning rate to baseline configured value.

        Intended to be called when re-starting training without performing a full global reset
        (the 'shock' flow), so LR matches the initial federation LR.
        """
        try:
            baseline_lr = self.config.participant.get("training_args", {}).get("learning_rate", None)
            if baseline_lr is None:
                return

            opt = None
            # Prefer model-attached optimizer, fall back to trainer optimizer
            mdl = getattr(self.trainer, 'model', None)
            if mdl is not None and hasattr(mdl, '_optimizer') and getattr(mdl, '_optimizer'):
                opt = getattr(mdl, '_optimizer')
            elif hasattr(self.trainer, 'optimizer') and getattr(self.trainer, 'optimizer'):
                opt = getattr(self.trainer, 'optimizer')
            elif hasattr(self.trainer, '_optimizer') and getattr(self.trainer, '_optimizer'):
                opt = getattr(self.trainer, '_optimizer')

            if opt is None:
                return

            for g in getattr(opt, 'param_groups', []):
                if 'lr' in g:
                    g['lr'] = baseline_lr

            logging.info(f"[Engine] Enforced baseline LR {baseline_lr} to optimizer param_groups.")

            # If trainer exposes helper to update LR, call it as well
            try:
                if hasattr(self.trainer, 'update_model_learning_rate'):
                    self.trainer.update_model_learning_rate(baseline_lr)
            except Exception:
                pass

        except Exception as e:
            logging.warning(f"[Engine] Failed to enforce baseline LR: {e}")

    """                                                     ##############################
                                                            #       MODEL CALLBACKS      #
                                                            ##############################
    """

    async def model_initialization_callback(self, source, message):
        logging.info(f"🤖  handle_model_message | Received model initialization from {source}")
        try:
            model = self.trainer.deserialize_model(message.parameters)
            self.trainer.set_model_parameters(model, initialize=True)
            logging.info("🤖  Init Model | Model Parameters Initialized")
            self.set_initialization_status(True)
            await (
                self.get_federation_ready_lock().release_async()
            )  # Enable learning cycle once the initialization is done
            try:
                await (
                    self.get_federation_ready_lock().release_async()
                )  # Release the lock acquired at the beginning of the engine
            except RuntimeError:
                pass
        except RuntimeError:
            pass

    async def model_update_callback(self, source, message):
        # --- FILTRO BLACKLIST ---
        if source in self.blacklist:
            logging.warning(f"⛔ Dropping model from BLACKLISTED node {source}.")
            return # Ignoramos el mensaje totalmente
        # ------------------------
        logging.info(f"🤖  handle_model_message | Received model update from {source} with round {message.round}")

        # ELIMINADO EL BLOQUEO DE SHADOW BAN AQUÍ.
        # Si bloqueamos aquí, el agregador nunca recibe el evento y la ronda se congela.
        # Dejamos que el agregador decida qué hacer con el modelo.

        if not self.get_federation_ready_lock().locked() and len(await self.get_federation_nodes()) == 0:
            logging.info("🤖  handle_model_message | There are no defined federation nodes")
            return

        decoded_model = self.trainer.deserialize_model(message.parameters)
        # Last model received from each neighbour, for the honeypot-guided immediate reseed
        # (Engine._reseed_now): post-conviction rounds are desynchronised, so the neighbour's model
        # is often missing from the very aggregation a reseed would rely on.
        self._last_neighbor_models[source] = (decoded_model, message.weight)

        # Pasamos el evento al sistema. El sistema de reputación (Addon) interceptará esto
        # y si es malo, le bajará el peso a 0, pero PERMITIRÁ que la ronda termine.
        updt_received_event = UpdateReceivedEvent(decoded_model, message.weight, source, message.round)
        await EventManager.get_instance().publish_node_event(updt_received_event)

    """                                                     ##############################
                                                            #      General callbacks     #
                                                            ##############################
    """

    async def _discovery_discover_callback(self, source, message):
        logging.info(
            f"🔍  handle_discovery_message | Trigger | Received discovery message from {source} (network propagation)"
        )
        current_connections = await self.cm.get_addrs_current_connections(myself=True)
        if source not in current_connections:
            logging.info(f"🔍  handle_discovery_message | Trigger | Connecting to {source} indirectly")
            await self.cm.connect(source, direct=False)
        async with self.cm.get_connections_lock():
            if source in self.cm.connections:
                # Update the latitude and longitude of the node (if already connected)
                if (
                    message.latitude is not None
                    and -90 <= message.latitude <= 90
                    and message.longitude is not None
                    and -180 <= message.longitude <= 180
                ):
                    self.cm.connections[source].update_geolocation(message.latitude, message.longitude)
                else:
                    logging.warning(
                        f"🔍  Invalid geolocation received from {source}: latitude={message.latitude}, longitude={message.longitude}"
                    )

    async def _control_alive_callback(self, source, message):
        # Health module is disabled by user request
        pass


    async def _control_leadership_transfer_callback(self, source, message):
        # Decodificación robusta Bytes -> String
        raw_log = getattr(message, "log", "")
        if isinstance(raw_log, bytes):
            msg_log = raw_log.decode('utf-8', errors='ignore')
        else:
            msg_log = str(raw_log) if raw_log else ""

        is_pivot = "MALICIOUS_PIVOT_TRANSFER" in msg_log
        is_honey = "HONEYPOT_TRANSFER:" in msg_log

        # Role filters:
        # A malicious node must still accept HONEYPOT transfers; otherwise
        # the source honeypot will wait forever for ACK and get stuck pivoting.
        if self._is_malicious and not (is_pivot or is_honey):
            return

        current_role = str(self.rb.get_role())

        # Allow HONEYPOT transfer OR MALICIOUS PIVOT to override a Honeypot
        if "HONEYPOT" in current_role:
            if is_pivot:
                 logging.info(f"🛡️  HONEYPOT detected Malicious Pivot attempt from {source}. REJECTING.")
                 msg = self.cm.create_message("control", "leadership_transfer_ack", log="REJECT")
                 asyncio.create_task(self.cm.send_message(source, msg))
                 return
            if not is_honey: return

        target_role = Role.AGGREGATOR
        honeypot_state = None
        honeypot_transfer_id = None

        if is_honey:
            logging.info(f"🍯 HONEYPOT TRANSFER from {source}")
            target_role = Role.HONEYPOT
            try:
                payload = msg_log.replace("HONEYPOT_TRANSFER:", "", 1)
                honeypot_state = json.loads(payload)
                if isinstance(honeypot_state, dict):
                    honeypot_transfer_id = honeypot_state.get("__handover_id")
                    self._incoming_honeypot_handover_id = honeypot_transfer_id
            except: pass
            incoming_mode = None
            incoming_epoch = None
            if isinstance(honeypot_state, dict):
                incoming_mode = honeypot_state.get("__handover_mode") or honeypot_state.get("handover_mode")
                incoming_epoch = honeypot_state.get("__honeypot_epoch", honeypot_state.get("honeypot_epoch"))
            try:
                incoming_epoch = int(incoming_epoch) if incoming_epoch is not None else None
            except Exception:
                incoming_epoch = None

            if getattr(self, "has_served_as_honeypot", False):
                block_until = int(getattr(self, "_honeypot_reaccept_block_until_round", -1))
                current_round = int(getattr(self, "round", 0))
                last_epoch_served = int(getattr(self, "_last_honeypot_epoch_served", -1))
                is_backtrack = incoming_mode == "backtrack"
                is_newer_epoch = incoming_epoch is not None and incoming_epoch > last_epoch_served
                if current_round < block_until and not is_backtrack:
                    logging.warning(
                        f"🛡️  Ignoring HONEYPOT transfer from {source}: cooldown active until round {block_until} "
                        f"(mode={incoming_mode}, epoch={incoming_epoch})."
                    )
                    reject_msg = self.cm.create_message("control", "leadership_transfer_ack", log="REJECT")
                    asyncio.create_task(self.cm.send_message(source, reject_msg))
                    return
                if incoming_epoch is not None and incoming_epoch <= last_epoch_served and not is_backtrack:
                    logging.warning(
                        f"🛡️  Ignoring stale HONEYPOT transfer from {source}: epoch={incoming_epoch} "
                        f"<= last_served={last_epoch_served}."
                    )
                    reject_msg = self.cm.create_message("control", "leadership_transfer_ack", log="REJECT")
                    asyncio.create_task(self.cm.send_message(source, reject_msg))
                    return
                logging.info(
                    f"🍯 Allowing controlled reactivation as Honeypot from {source} "
                    f"(mode={incoming_mode}, epoch={incoming_epoch}, newer_epoch={is_newer_epoch})."
                )
        elif is_pivot:
             logging.info(f"💀 MALICIOUS INFECTION from {source}")
             target_role = Role.MALICIOUS
             try:
                 parts = msg_log.split("MALICIOUS_PIVOT_TRANSFER:", 1)
                 if len(parts) > 1 and parts[1]:
                     malicious_config = json.loads(parts[1])
                     self.config.participant["adversarial_args"] = malicious_config
                     logging.info("💀 Malicious Configuration Injected into Victim Node.")

                 # FIX: Unblock the attacker to allow ACK and future coordination
                 if hasattr(self, "_reputation"):
                      if source in self._reputation.permanently_blocked:
                          logging.info(f"💀 Unblocking Attacker {source} in Reputation to accept infection.")
                          self._reputation.permanently_blocked.discard(source)

                 # Attempt to remove from network blacklist if exists
                 if hasattr(self.cm, "bl"):
                      asyncio.create_task(self.cm.bl.remove_from_blacklist(source))

             except Exception as e:
                 logging.warning(f"Failed to parse malicious payload or unblock attacker: {e}")

        # --- FIX: PREVENT GENERIC TRANSFER OVERWRITING HONEYPOT ---
        if target_role == Role.AGGREGATOR:
            # Check if we are ALREADY a Honeypot (Active protection)
            if self.rb.get_role() == Role.HONEYPOT:
                logging.warning(f"🛡️  Ignoring generic Leadership Transfer from {source} because I am an active HONEYPOT.")
                return

            # Check if we have a pending high-priority role (HONEYPOT)
            # We need to peek at the next role without consuming it.
            # Ideally this should be a method in RoleBehavior, but accessing protected member is acceptable here for the fix.
            if hasattr(self.rb, "_next_role_locker") and hasattr(self.rb, "_next_role"):
                async with self.rb._next_role_locker:
                    if self.rb._next_role == Role.HONEYPOT:
                        logging.warning(f"🛡️  Ignoring generic Leadership Transfer from {source} because HONEYPOT transition is pending.")
                        return

        # --- FIX: CLEAR PENDING UPDATES IF BECOMING HONEYPOT ---
        if target_role == Role.HONEYPOT:
             logging.info("🍯  Enforcing Honeypot Priority: Clearing pending role scheduling.")

             # FIX: Force Aggregation Interruption
             # If we are waiting for updates (in get_aggregation), we must stop waiting because
             # legitimate neighbors might stop sending updates if they know we switched roles.
             if self.aggregator:
                 logging.info("🍯  Forcing Aggregator to stop waiting (Interruption by Role Transfer)")
                 await self.aggregator.notify_all_updates_received()

             # FIX: Send ACK IMMEDIATELY so the sender can decommission within the 30s timeout.
             # Previously, the ACK was deferred to update_self_role() (~32s later),
             # always arriving 2s after the sender's 30s timeout → duplicate honeypots.
             # Pre-ack only confirms reception, not activation of new honeypot role.
             ack_log = (
                 f"HONEYPOT_PREACK:{honeypot_transfer_id}"
                 if honeypot_transfer_id else
                 "HONEYPOT_PREACK"
             )
             ack_msg = self.cm.create_message("control", "leadership_transfer_ack", log=ack_log)
             asyncio.create_task(self.cm.send_message(source, ack_msg))
             logging.info(
                 f"🍯  Immediate ACK sent to {source} for HONEYPOT transfer"
                 f" (handover_id={honeypot_transfer_id if honeypot_transfer_id else 'none'})"
             )

             # Keep transfer source to emit FINAL ACK only after role is actually applied.
             await self.rb.set_next_role(target_role, source_to_notificate=source)

             if honeypot_state:
                 self._pending_honeypot_state = honeypot_state

             if not await self._round_in_process_lock.locked_async():
                 # Immediate update
                 self._role_behavior = change_role_behavior(self.rb, target_role, self, self.config)
                 if honeypot_state:
                      transfer_source = self._role_behavior.manager.import_state(honeypot_state)
                      if transfer_source:
                          if hasattr(self._role_behavior, "set_transfer_source"):

                              self._role_behavior.set_transfer_source(transfer_source)

                          else:

                              if hasattr(self._role_behavior, "set_transfer_source"):
                                  self._role_behavior.set_transfer_source(transfer_source)
                              else:
                                  self._role_behavior._honeypot_transfer_source = transfer_source
                          logging.info(f"[Engine] ✅ Transfer source assigned to role_behavior: {transfer_source}")
                      # Reset detection history to give neighbors a fresh start (they might have our old bait)
                      if hasattr(self._role_behavior, '_detection_history'):
                          self._role_behavior._detection_history.clear()
                          logging.info("[Engine] 🔄 Detection history reset - giving neighbors fresh start")

                 # Re-set next role to ensure update_self_role consumes it cleanly if called
                 await self.rb.set_next_role(target_role, source_to_notificate=source)
                 await self.update_self_role()
             return
        # -------------------------------------------------------

        if await self._round_in_process_lock.locked_async():
            # FIX: Send ACK immediately to prevent timeout at sender (Malicious Pivot)
            # relying on update_self_role at next round is too slow for 3s timeout.
            logging.info(f"Cycle active. Scheduling role {target_role} for next round. Sending immediate ACK to {source}.")
            ack_log = (
                f"HONEYPOT_PREACK:{honeypot_transfer_id}"
                if target_role == Role.HONEYPOT and honeypot_transfer_id else
                None
            )
            message = self.cm.create_message("control", "leadership_transfer_ack", log=ack_log)
            asyncio.create_task(self.cm.send_message(source, message))

            # Pass source_to_notificate=None so update_self_role doesn't send a duplicate ACK later
            await self.rb.set_next_role(target_role, source_to_notificate=None)

            if honeypot_state: self._pending_honeypot_state = honeypot_state
        else:
            self._role_behavior = change_role_behavior(self.rb, target_role, self, self.config)
            if target_role == Role.HONEYPOT and honeypot_state:
                 transfer_source = self._role_behavior.manager.import_state(honeypot_state)
                 if transfer_source:
                     if hasattr(self._role_behavior, "set_transfer_source"):
                         self._role_behavior.set_transfer_source(transfer_source)
                     else:
                         self._role_behavior._honeypot_transfer_source = transfer_source
                     logging.info(f"[Engine] ✅ Transfer source assigned to role_behavior: {transfer_source}")
                 # Reset detection history to give neighbors a fresh start (they might have our old bait)
                 if hasattr(self._role_behavior, '_detection_history'):
                     self._role_behavior._detection_history.clear()
                     logging.info("[Engine] 🔄 Detection history reset - giving neighbors fresh start")
            await self.rb.set_next_role(target_role, source_to_notificate=source)
            await self.update_self_role()

    async def _control_leadership_transfer_ack_callback(self, source, message):
        logging.info(f"🔧  handle_control_message | Trigger | Received leadership transfer ack message from {source}")

        current_role_val = str(self.rb.get_role())

        # --- Handling for Malicious Node Pivot ACK ---
        if "malicious" in current_role_val.lower():
             if hasattr(self.rb, "_pivot_ack_event"):
                  raw_log = getattr(message, "log", "")
                  msg_log = raw_log.decode('utf-8', errors='ignore') if isinstance(raw_log, bytes) else (str(raw_log) if raw_log else "")

                  is_rejected = "REJECT" in msg_log
                  if is_rejected:
                       self.rb._pivot_success = False
                       logging.info(f"[Malicious] Received REJECT ACK from {source}.")
                  else:
                       self.rb._pivot_success = True
                       self.rb._last_pivot_target = source
                       logging.info(f"[Malicious] Received SUCCESS ACK from {source}.")

                  self.rb._pivot_ack_event.set()
             return

        if "honeypot" in current_role_val.lower():
            if hasattr(self, '_waiting_honeypot_handover') and self._waiting_honeypot_handover:
                raw_log = getattr(message, "log", "")
                msg_log = raw_log.decode('utf-8', errors='ignore') if isinstance(raw_log, bytes) else (str(raw_log) if raw_log else "")
                ack_handover_id = None
                if "REJECT" in msg_log:
                    logging.warning(f"❌ Honeypot handover to {source} was rejected.")
                    if hasattr(self.rb, "handle_honeypot_handover_reject"):
                        try:
                            self.rb.handle_honeypot_handover_reject(source)
                        except Exception as exc:
                            logging.warning(f"Failed to process honeypot handover rejection for {source}: {exc}")
                    self._waiting_honeypot_handover = False
                    if hasattr(self.rb, "_pending_handover_id"):
                        self.rb._pending_handover_id = None
                    if hasattr(self.rb, "_pending_pivot_candidate"):
                        self.rb._pending_pivot_candidate = None
                    if hasattr(self.rb, "_pending_honeypot_epoch"):
                        self.rb._pending_honeypot_epoch = None
                    if hasattr(self.rb, "_pending_handover_mode"):
                        self.rb._pending_handover_mode = None
                    if hasattr(self.rb, "_last_pivot_target"):
                        self.rb._last_pivot_target = None
                    return
                if "HONEYPOT_FINAL_ACK:" in msg_log:
                    try:
                        ack_handover_id = msg_log.split("HONEYPOT_FINAL_ACK:", 1)[1].strip() or None
                    except Exception:
                        ack_handover_id = None
                elif "HONEYPOT_ACK:" in msg_log:
                    # Backward compatibility with previous log tag.
                    try:
                        ack_handover_id = msg_log.split("HONEYPOT_ACK:", 1)[1].strip() or None
                    except Exception:
                        ack_handover_id = None
                elif "HONEYPOT_PREACK:" in msg_log:
                    logging.info(f"🍯 Received PREACK from {source}. Waiting for FINAL ACK before retiring.")
                    return

                expected_handover_id = getattr(self.rb, "_pending_handover_id", None)
                expected_target = getattr(self.rb, "_pending_pivot_candidate", None)

                if expected_target and source != expected_target:
                    logging.warning(
                        f"Ignoring ACK from {source}: expected pending handover target is {expected_target}."
                    )
                    return

                if expected_handover_id:
                    if not ack_handover_id:
                        logging.warning(
                            f"Ignoring ACK from {source}: missing handover correlation id "
                            f"(expected {expected_handover_id})."
                        )
                        return
                    if ack_handover_id != expected_handover_id:
                        logging.warning(
                            f"Ignoring ACK from {source}: handover id mismatch "
                            f"(ack={ack_handover_id}, expected={expected_handover_id})."
                        )
                        return

                logging.info(f"✅  Honeypot Handover Confirmed by {source}. I can now retire with honor.")
                self.has_served_as_honeypot = True # FIX: Ensure we don't get re-promoted by factory
                # Block immediate re-acceptance of honeypot transfers for a few rounds.
                self._honeypot_reaccept_block_until_round = getattr(self, "round", 0) + 3
                pending_epoch = getattr(self.rb, "_pending_honeypot_epoch", None)
                if pending_epoch is not None:
                    self._last_honeypot_epoch_served = int(pending_epoch)
                self._waiting_honeypot_handover = False
                if hasattr(self, "_role_behavior") and hasattr(self._role_behavior, "deactivate_honeypot"):
                    self._role_behavior.deactivate_honeypot()
                if hasattr(self.rb, "_pending_handover_id"):
                    self.rb._pending_handover_id = None
                if hasattr(self.rb, "_pending_pivot_candidate"):
                    self.rb._pending_pivot_candidate = None
                if hasattr(self.rb, "_pending_honeypot_epoch"):
                    self.rb._pending_honeypot_epoch = None
                if hasattr(self.rb, "_pending_handover_mode"):
                    self.rb._pending_handover_mode = None
                target_role = Role.AGGREGATOR

                if await self._round_in_process_lock.locked_async():
                    logging.info(f"Cycle active. Setting next role to {target_role} for next round.")
                    await self.rb.set_next_role(target_role)
                else:
                    try:
                        self._role_behavior = change_role_behavior(self.rb, target_role, self, self.config)
                        await self.rb.set_next_role(target_role)
                        await self.update_self_role()
                        logging.info(f"🔄  Role switched to {target_role} immediately.")
                    except Exception as e:
                        logging.error(f"Error switching role immediately: {e}")
            else:
                logging.warning("Received Role ACK but I wasn't waiting for a handover. Ignoring.")
            return

        target_role = Role.AGGREGATOR

        if await self._round_in_process_lock.locked_async():
            logging.info("Learning cycle is executing, role behavior will be modified next round")
            await self.rb.set_next_role(target_role)
        else:
            if not self._round_in_process_lock: return
            try:
                lock_task = asyncio.create_task(self._round_in_process_lock.acquire_async())
                await asyncio.wait_for(lock_task, timeout=3)

                # --- POST-LOCK SAFETY CHECK ---
                if "honeypot" in str(self.rb.get_role()).lower():
                     logging.warning("🛑 ACK processing Aborted: I became a HONEYPOT while waiting for lock.")
                     if self._round_in_process_lock.locked():
                         await self._round_in_process_lock.release_async()
                     return
                # ------------------------------

                try:
                    await self.rb.set_next_role(target_role)
                    await self.update_self_role()
                except Exception as e:
                     logging.error(f"Error updating role in ACK flow: {e}")

                if self._round_in_process_lock.locked():
                    self._round_in_process_lock.release()
            except Exception as e:
                logging.error(f"Error in ACK callback: {e}")
                # Ensure lock is released even in catastrophic failure
                if hasattr(self, '_round_in_process_lock') and self._round_in_process_lock.locked():
                     self._round_in_process_lock.release()

    async def _connection_connect_callback(self, source, message):
        logging.info(f"🔗  handle_connection_message | Trigger | Received connection message from {source}")
        current_connections = await self.cm.get_addrs_current_connections(myself=True)
        if source not in current_connections:
            logging.info(f"🔗  handle_connection_message | Trigger | Connecting to {source}")
            await self.cm.connect(source, direct=True)

    async def _connection_disconnect_callback(self, source, message):
        logging.info(f"🔗  handle_connection_message | Trigger | Received disconnection message from {source}")
        await self.cm.disconnect(source, mutual_disconnection=False)

    async def _federation_federation_ready_callback(self, source, message):
        logging.info(f"📝  handle_federation_message | Trigger | Received ready federation message from {source}")
        if self.config.participant["device_args"]["start"]:
            logging.info(f"📝  handle_federation_message | Trigger | Adding ready connection {source}")
            await self.cm.add_ready_connection(source)

    async def _federation_federation_start_callback(self, source, message):
        logging.info(f"📝  handle_federation_message | Trigger | Received start federation message from {source}")
        await self.create_trainer_module()

    async def _federation_federation_models_included_callback(self, source, message):
        logging.info(f"📝  handle_federation_message | Trigger | Received aggregation finished message from {source}")
        current_round = await self.get_round()
        try:
            await self.cm.get_connections_lock().acquire_async()
            if current_round is not None and source in self.cm.connections:
                try:
                    if message is not None and len(message.arguments) > 0:
                        self.cm.connections[source].update_round(int(message.arguments[0])) if message.round in [
                            current_round - 1,
                            current_round,
                        ] else None
                except Exception as e:
                    logging.exception(f"Error updating round in connection: {e}")
            else:
                logging.error(f"Connection not found for {source}")
        except Exception as e:
            logging.exception(f"Error updating round in connection: {e}")
        finally:
            await self.cm.get_connections_lock().release_async()

    async def _reputation_share_table_callback(self, source, message):
        # --- FIX: EL NODO MALICIOSO NO ENVÍA NI REENVÍA REPUTACIÓN ---
        if self._is_malicious:
            return
        current_node = self.addr
        target_node = message.node_id

        # Guardar en nuestra base de datos de reputación
        if hasattr(self, '_reputation') and self._reputation is not None:
            # NEW: Mark source as an active reporter (Honest behavior indicator)
            if hasattr(self._reputation, "mark_reporter"):
                self._reputation.mark_reporter(source)

            # Ignoramos reportes sobre nosotros mismos para no "ensuciar" nuestra memoria
            if target_node != current_node:
                key = (source, target_node, message.round) # Usamos 'source' como el reportero original si es posible, o el nodo que nos lo envía

                # IMPORTANTE: Para evitar bucles infinitos de mensajes,
                # solo procesamos si no hemos visto este dato exacto en esta ronda.
                if key not in self._reputation.reputation_with_all_feedback:
                    self._reputation.reputation_with_all_feedback[key] = []
                    self._reputation.reputation_with_all_feedback[key].append(message.score)

                    if hasattr(self._reputation, "register_accusation"):
                        self._reputation.register_accusation(suspect=target_node, reporter=source, score=message.score)

                    # [FIX] LÓGICA DE GOSSIP (COTILLEO) INTEGRADA
                    # Si recibimos un dato nuevo, lo contamos a nuestros vecinos (excepto al que nos lo envió)
                    # Esto permite que la información viaje por toda la red hasta el Honeypot.
                    neighbors = await self.cm.get_addrs_current_connections(only_direct=True)
                    for nei in neighbors:
                        # No se lo devolvemos a quien nos lo envió, ni al nodo acusado
                        if nei != source and nei != message.node_id:
                            # Creamos una copia del mensaje o reenviamos el mismo
                            gossip_msg = self.cm.create_message(
                                "reputation",
                                "share_table",
                                node_id=message.node_id,
                                score=message.score,
                                round=message.round
                            )
                            asyncio.create_task(self.cm.send_message(nei, gossip_msg))

    async def _control_model_reset_flood_callback(self, source, message):
        """
        Recibe y propaga orden de REINICIO de modelo del Honeypot.
        Esto permite que la federación se recupere tras limpiar el envenenamiento.
        """
        if not message or not hasattr(message, 'log'):
            return

        try:
            payload_str = message.log.decode('utf-8') if isinstance(message.log, bytes) else str(message.log)
            payload = json.loads(payload_str)
        except Exception as e:
            logging.error(f"Error parsing model_reset_flood message: {e}")
            return

        if not isinstance(payload, dict) or payload.get("type") != "model_reset_flood":
            return

        try:
            round_num = payload.get("round", 0)
            source_honeypot = payload.get("source_honeypot", "unknown")

            # Deduplicación
            canonical_content = json.dumps(payload, sort_keys=True)
            hash_val = hashlib.sha256(canonical_content.encode()).hexdigest()

            if hash_val in self._processed_model_reset_floods:
                return

            self._processed_model_reset_floods[hash_val] = True

            # IDEMPOTENCY BY ATTACKER: only ONE reset per blocked attacker, ever. Without this,
            # a reset re-emitted with a different target_round (or by a second honeypot) passes
            # the payload-hash dedup above and re-wipes the model every round — the network never
            # converges (observed 2026-07-13/14 reset runs: 74-92 resets, accuracy pinned ~0.10).
            blocked_attacker = payload.get("blocked")
            if blocked_attacker is not None:
                if not hasattr(self, "_reset_done_for_attacker"):
                    self._reset_done_for_attacker = set()
                if blocked_attacker in self._reset_done_for_attacker:
                    logging.debug(f"[Engine] Reset already applied for attacker {blocked_attacker}; ignoring duplicate.")
                    return
                self._reset_done_for_attacker.add(blocked_attacker)

            target_reset_round = payload.get("target_round")

            if target_reset_round is not None:
                logging.warning(f"📅 MODEL RESET SCHEDULED for Round {target_reset_round} (Current: {self.round})")
                self._pending_reset_round = target_reset_round
            else:
                # Fallback for old/legacy reset messages
                logging.warning("⚠️ Received model reset without target_round. Executing IMMEDIATELY (Legacy mode).")
                try:
                    await self.reinitialize_model()
                except Exception as e:
                    logging.error(f"❌ Error during legacy model reinitialization: {e}. Continuing propagation.")

            # Propagar a los vecinos
            neighbors = set(self.cm.connections.keys())
            if source in neighbors:
                neighbors.discard(source)

            if neighbors:
                logging.debug(f"[Honeypot] 📡 Forwarding MODEL RESET to {len(neighbors)} neighbors")
                fwd_message = self.cm.create_message(
                    "control",
                    "model_reset_flood",
                    log=canonical_content
                )

                for neighbor in neighbors:
                    asyncio.create_task(self.cm.send_message(neighbor, fwd_message))

        except Exception as e:
            logging.error(f"Error processing model_reset_flood: {e}", exc_info=True)

    async def reinitialize_model(self):
        """
        Reinicia los pesos del modelo a su estado original y resetea contadores.
        Replica el comportamiento de un inicio de federación baseline limpio:
        - Cada nodo usa su propia semilla aleatoria (pesos diversos, no idénticos)
        - A continuación propaga su modelo con la estrategia "initialization"
          para que los vecinos intercambien y agreguen los pesos frescos,
          exactamente igual que en la Ronda 0 de una federación baseline.
        """
        # Stop training IMMEDIATELY to prevent further corruption
        if self.trainer and hasattr(self.trainer, '_trainer') and getattr(self.trainer, '_trainer', None):
            logging.warning("🛑 Stopping current PyTorch Lightning training loop to allow clean reset.")
            self.trainer._trainer.should_stop = True

        async with self.trainning_in_progress_lock:
            logging.warning("🧹 Re-initializing model weights to recover from poisoning...")

            # SYNCED RESET: All nodes reinitialize with the same random seed.
            # This ensures they start from the SAME point in the loss landscape,
            # just like the natural baseline startup (Round 0).
            # RCA 15:30: Without a common seed, each node starts with different
            # random weights, making the first aggregation purely noisy and
            # sabotaging recovery (stagnation at random level).
            import torch
            import random
            import numpy as np

            # Use the random seed from scenario_args if available, fallback to 42
            scenario_args = self.config.participant.get("scenario_args", {})
            sync_seed = scenario_args.get("random_seed", 42)
            torch.manual_seed(sync_seed)
            torch.cuda.manual_seed_all(sync_seed)
            np.random.seed(sync_seed)
            random.seed(sync_seed)

            def weights_init(m):
                if hasattr(m, 'reset_parameters'):
                    m.reset_parameters()

            self.trainer.model.apply(weights_init)
            self.trainer.model.set_updated_round(self.round)
            logging.warning(f"🧹 Model weights re-initialized with SYNC_SEED={sync_seed} (Baseline startup replication).")

            # NEW: Set recovery phase (Shock Training) or warmup
            self._warmup_rounds = 0
            self._recovery_rounds = 0
            logging.warning(f"🚀 Post-reset: Warmup/Recovery disabled for baseline replication.")

            # Clear optimizer state (momentum, Adam buffers)
            if hasattr(self.trainer.model, 'reset_optimizer_state'):
                self.trainer.model.reset_optimizer_state()
            elif hasattr(self.trainer.model, '_optimizer') and self.trainer.model._optimizer:
                logging.warning("🧹 Falling back to manual optimizer state clear...")
                self.trainer.model._optimizer.state.clear()

            # Emit GlobalModelResetEvent to purge stale aggregation buffers
            logging.warning("🔔 Emitting GlobalModelResetEvent to purge aggregation buffers.")
            # Attach snapshot of permanently blocked nodes (if reputation addon present)
            blocked_snapshot = None
            try:
                if hasattr(self, '_reputation') and hasattr(self._reputation, 'permanently_blocked'):
                    blocked_snapshot = list(self._reputation.permanently_blocked)
            except Exception:
                blocked_snapshot = None

            await EventManager.get_instance().publish_node_event(GlobalModelResetEvent(source_honeypot="origin", round=self.round, blocked_list=blocked_snapshot))

            # REMOVED: Redundant initialization flood (redundant with SYNC_SEED and noisy mid-run).
            # Everyone already knows the SYNC_SEED, so they are already in sync.
            logging.warning("✨ Model reset complete. Federation correctly synced via SYNC_SEED.")

            logging.warning("✨ Model reset complete. Federation will restart from baseline-equivalent state.")


    async def register_events_callbacks(self):
        await self.init_message_callbacks()
        await EventManager.get_instance().subscribe_node_event(AggregationEvent, self.broadcast_models_include)

    async def init_message_callbacks(self):
        logging.info("Registering callbacks for MessageEvents...")
        await self.register_message_events_callbacks()
        # Additional callbacks not registered automatically
        await self.register_message_callback(("model", "initialization"), "model_initialization_callback")
        await self.register_message_callback(("model", "update"), "model_update_callback")

    async def register_message_events_callbacks(self):
        me_dict = self.cm.get_messages_events()
        message_events = [
            (message_name, message_action)
            for (message_name, message_actions) in me_dict.items()
            for message_action in message_actions
        ]
        for event_type, action in message_events:
            callback_name = f"_{event_type}_{action}_callback"
            method = getattr(self, callback_name, None)

            if callable(method):
                await EventManager.get_instance().subscribe((event_type, action), method)

    async def register_message_callback(self, message_event: tuple[str, str], callback: str):
        event_type, action = message_event
        method = getattr(self, callback, None)
        if callable(method):
            await EventManager.get_instance().subscribe((event_type, action), method)

    """                                                     ##############################
                                                            #    ENGINE FUNCTIONALITY    #
                                                            ##############################
    """

    async def _aditional_node_start(self):
        """
        Starts the initialization process for an additional node joining the federation.

        This method triggers the situational awareness module to initiate a late connection
        process to discover and join the federation. Once connected, it starts the learning
        process asynchronously.
        """
        logging.info(f"Aditional node | {self.addr} | going to stablish connection with federation")
        await self.sa.start_late_connection_process()
        # continue ..
        logging.info("Creating trainer service to start the federation process..")
        asyncio.create_task(self._start_learning_late())

    async def update_neighbors(self, removed_neighbor_addr, neighbors, remove=False):
        """
        Updates the internal list of federation neighbors and publishes a neighbor update event.

        Args:
            removed_neighbor_addr (str): Address of the neighbor that was removed (or affected).
            neighbors (set): The updated set of current federation neighbors.
            remove (bool): Flag indicating whether the specified neighbor was removed (True)
                        or added (False).

        Publishes:
            UpdateNeighborEvent: An event describing the neighbor update, for use by listeners.
        """
        await self.update_federation_nodes(neighbors)
        updt_nei_event = UpdateNeighborEvent(removed_neighbor_addr, remove)
        asyncio.create_task(EventManager.get_instance().publish_node_event(updt_nei_event))

    async def broadcast_models_include(self, age: AggregationEvent):
        """
        Broadcasts a message to federation neighbors indicating that aggregation is ready.

        Args:
            age (AggregationEvent): The event containing information about the completed aggregation.

        Sends:
            federation_models_included: A message containing the round number of the aggregation.
        """
        logging.info(f"🔄  Broadcasting MODELS_INCLUDED for round {await self.get_round()}")
        current_round = await self.get_round()
        message = self.cm.create_message(
            "federation", "federation_models_included", [str(arg) for arg in [current_round]]
        )
        asyncio.create_task(self.cm.send_message_to_neighbors(message))

    async def update_model_learning_rate(self, new_lr):
        """
        Updates the learning rate of the current training model.

        Args:
            new_lr (float): The new learning rate to apply to the trainer model.

        This method ensures that the operation is protected by a lock to avoid
        conflicts with ongoing training operations.
        """
        await self.trainning_in_progress_lock.acquire_async()
        logging.info("Update | learning rate modified...")
        self.trainer.update_model_learning_rate(new_lr)
        await self.trainning_in_progress_lock.release_async()

    async def _start_learning_late(self):
        """
        Initializes the training process for a node joining the federation after it has already started.

        This method retrieves the training configuration from the situational awareness module,
        including the model parameters, total number of training rounds, current round, and number
        of epochs. It initializes the model and the trainer accordingly, and starts the learning cycle.

        Locks:
            - Acquires and releases `learning_cycle_lock` to ensure exclusive access during setup.
            - Acquires and updates `round` via `round_lock`.
            - Releases `federation_ready_lock` to indicate that the node is ready to begin learning.

        Handles:
            - Late start by setting model parameters and synchronization state.
            - Runtime exceptions gracefully in case of double lock releases or other race conditions.

        Logs important initialization information and direct connection state before training begins.
        """
        await self.learning_cycle_lock.acquire_async()
        try:
            model_serialized, rounds, round, _epochs = await self.sa.get_trainning_info()
            self.total_rounds = rounds
            epochs = _epochs
            await self.get_round_lock().acquire_async()
            self.round = round
            await self.get_round_lock().release_async()
            await self.learning_cycle_lock.release_async()
            print_msg_box(
                msg="Starting Federated Learning process...",
                indent=2,
                title="Start of the experiment late",
            )
            logging.info(f"Trainning setup | total rounds: {rounds} | current round: {round} | epochs: {epochs}")
            direct_connections = await self.cm.get_addrs_current_connections(only_direct=True)
            logging.info(f"Initial DIRECT connections: {direct_connections}")
            await asyncio.sleep(1)
            try:
                logging.info("🤖  Initializing model...")
                await asyncio.sleep(1)
                model = self.trainer.deserialize_model(model_serialized)
                self.trainer.set_model_parameters(model, initialize=True)
                logging.info("Model Parameters Initialized")
                self.set_initialization_status(True)
                await (
                    self.get_federation_ready_lock().release_async()
                )  # Enable learning cycle once the initialization is done
                try:
                    await (
                        self.get_federation_ready_lock().release_async()
                    )  # Release the lock acquired at the beginning of the engine
                except RuntimeError:
                    pass
            except RuntimeError:
                pass

            self.trainer.set_epochs(epochs)
            self.trainer.set_current_round(round)
            self.trainer.create_trainer()
            await self._learning_cycle()

        finally:
            if await self.learning_cycle_lock.locked_async():
                await self.learning_cycle_lock.release_async()

    async def create_trainer_module(self):
        asyncio.create_task(self._start_learning())
        logging.info("Started trainer module...")

    async def start_communications(self):
        """
        Initializes communication with neighboring nodes and registers internal event callbacks.

        This method performs the following steps:
        1. Registers all event callbacks used by the node.
        2. Parses the list of initial neighbors from the configuration and initiates communications with them.
        3. Waits for half of the configured grace time to allow initial network stabilization.

        This grace period provides time for initial peer discovery and message exchange
        before other services or training processes begin.
        """
        await self.register_events_callbacks()
        initial_neighbors = self.config.participant["network_args"]["neighbors"].split()
        await self.cm.start_communications(initial_neighbors)
        await asyncio.sleep(self.config.participant["misc_args"]["grace_time_connection"] // 2)

    async def deploy_components(self):
        """
        Initializes and deploys the core components required for node operation in the federation.

        This method performs the following actions:
        1. Initializes the aggregator, which handles the model aggregation process.
        2. Optionally initializes the situational awareness module if enabled in the configuration.
        3. Sets up the reputation system if enabled.
        4. Starts the reporting service for logging and monitoring purposes.
        5. Deploys any additional add-ons registered via the addon manager.

        This method ensures all critical and optional components are ready before
        the federated learning process starts.
        """
        await self.aggregator.init()
        if "situational_awareness" in self.config.participant:
            await self.sa.init()
        if self.config.participant["defense_args"]["reputation"]["enabled"] or \
           self.config.participant["defense_args"].get("honeypot", {}).get("enabled", False):
            if hasattr(self, "_reputation"):
                await self._reputation.setup()
        await self._reporter.start()
        await self._addon_manager.deploy_additional_services()

    async def deploy_federation(self):
        """
        Manages the startup logic for the federated learning process.

        The behavior is determined by the configuration:
        - If the device is responsible for starting the federation:
        1. Waits for a configured grace period to allow peers to initialize.
        2. Waits until the network is ready (all nodes are prepared).
        3. Sends a 'FEDERATION_START' message to notify neighbors.
        4. Initializes the trainer module and marks the node as ready.

        - If the device is not the starter:
        1. Sends a 'FEDERATION_READY' message to neighbors.
        2. Waits passively for a start signal from the initiating node.

        This function ensures proper synchronization and coordination before the federated rounds begin.
        """
        await self.federation_ready_lock.acquire_async()
        if self.config.participant["device_args"]["start"]:
            logging.info(
                f"💤  Waiting for {self.config.participant['misc_args']['grace_time_start_federation']} seconds to start the federation"
            )
            await asyncio.sleep(self.config.participant["misc_args"]["grace_time_start_federation"])
            if self.round is None:
                while not await self.cm.check_federation_ready():
                    await asyncio.sleep(1)
                logging.info("Sending FEDERATION_START to neighbors...")
                message = self.cm.create_message("federation", "federation_start")
                await self.cm.send_message_to_neighbors(message)
                await self.get_federation_ready_lock().release_async()
                await self.create_trainer_module()
                self.set_initialization_status(True)
            else:
                logging.info("Federation already started")

        else:
            logging.info("Sending FEDERATION_READY to neighbors...")
            message = self.cm.create_message("federation", "federation_ready")
            await self.cm.send_message_to_neighbors(message)
            logging.info("💤  Waiting until receiving the start signal from the start node")
            asyncio.create_task(self._federation_start_watchdog())

    async def _federation_start_watchdog(self):
        """
        Watchdog for non-start nodes: if federation_start is never received (e.g., due to
        a connection drop during the startup race), force-start training after a timeout.
        This prevents nodes from being stuck indefinitely waiting for a message that was
        already sent before their connection was fully established.
        """
        grace = self.config.participant["misc_args"].get("grace_time_start_federation", 30)
        watchdog_timeout = max(120, grace * 4)
        await asyncio.sleep(watchdog_timeout)
        if self.round is None:
            logging.warning(
                f"⚠️ [Watchdog] No federation_start received after {watchdog_timeout}s. "
                f"Forcing trainer start to avoid deadlock."
            )
            await self.create_trainer_module()

    async def _start_learning(self):
        """
        Starts the federated learning process from the beginning if no prior round exists.

        This method performs the following sequence:
        1. Acquires the learning cycle lock to ensure exclusive execution.
        2. If no round has been initialized:
        - Reads total rounds and epochs from the configuration.
        - Sets the initial round to 0 and releases the round lock.
        - Waits for the federation to be ready if the device is not the starter.
        - If the device is the starter, it propagates the initial model to neighbors.
        - Sets the number of epochs and creates the trainer instance.
        - Initiates the federated learning cycle.
        3. If a round already exists and the lock is still held, it is released to avoid deadlock.

        This method ensures that the learning process is initialized safely and only once,
        synchronizing startup across nodes and managing dependencies on federation readiness.
        """
        await self.learning_cycle_lock.acquire_async()
        try:
            if self.round is None:
                self.total_rounds = self.config.participant["scenario_args"]["rounds"]
                epochs = self.config.participant["training_args"]["epochs"]
                await self.get_round_lock().acquire_async()
                self.round = 0
                await self.get_round_lock().release_async()
                await self.learning_cycle_lock.release_async()
                print_msg_box(
                    msg="Starting Federated Learning process...",
                    indent=2,
                    title="Start of the experiment",
                )
                direct_connections = await self.cm.get_addrs_current_connections(only_direct=True)
                undirected_connections = await self.cm.get_addrs_current_connections(only_undirected=True)
                logging.info(
                    f"Initial DIRECT connections: {direct_connections} | Initial UNDIRECT participants: {undirected_connections}"
                )
                logging.info("💤  Waiting initialization of the federation...")
                # Lock to wait for the federation to be ready (only affects the first round, when the learning starts)
                # Only applies to non-start nodes --> start node does not wait for the federation to be ready
                # --- FIX: INICIO ---
                try:
                    # Esperamos máximo 60 segundos a que llegue la señal de "Ready"
                    await asyncio.wait_for(self.get_federation_ready_lock().acquire_async(), timeout=60.0)
                except asyncio.TimeoutError:
                    logging.warning("⚠️ Timeout esperando inicio de federación (DEADLOCK PREVENIDO).")

                    # Verificamos si tenemos vecinos conectados. Si los hay, forzamos el inicio.
                    active_neighbors = await self.cm.get_addrs_current_connections(only_direct=True)
                    if len(active_neighbors) > 0:
                        logging.info(f"✅ Se detectaron {len(active_neighbors)} vecinos activos. Procediendo con el entrenamiento forzosamente.")
                    else:
                        logging.error("❌ Timeout y sin vecinos. Es posible que el nodo quede aislado.")
                # --- FIX: FIN ---
                if self.config.participant["device_args"]["start"]:
                    logging.info("Propagate initial model updates.")

                    mpe = ModelPropagationEvent(await self.cm.get_addrs_current_connections(only_direct=True, myself=False), "initialization")
                    await EventManager.get_instance().publish_node_event(mpe)

                    await self.get_federation_ready_lock().release_async()

                self.trainer.set_epochs(epochs)
                self.trainer.create_trainer()

                await self._learning_cycle()
            else:
                if await self.learning_cycle_lock.locked_async():
                    await self.learning_cycle_lock.release_async()
        finally:
            if await self.learning_cycle_lock.locked_async():
                await self.learning_cycle_lock.release_async()

    async def _waiting_model_updates(self):
        logging.info(f"💤  Waiting convergence in round {self.round}.")
        try:
            # TODOS esperan (incluido malicioso) para no romper el ritmo
            # Eliminado timeout hardcoded de 30s. El agregador gestiona su propio timeout por configuración.
            params = await self.aggregator.get_aggregation()

            if params is not None:
                logging.info(f"✅ Aggregation returned model parameters (size: {len(params)} layers)")
                if self._is_malicious:
                    adv = self.config.participant.get("adversarial_args", {}).get("attack_params", {}) or {}
                    if adv.get("adaptive") == "frozen_head":
                        # Adaptive attacker: adopt the network's classifier (stealth) but keep its own features.
                        import torch
                        dense = {f"{n}.{k}" for n, m in self.trainer.model.named_modules()
                                 if isinstance(m, torch.nn.Linear) for k, _ in m.named_parameters()}
                        state = self.trainer.model.state_dict()
                        for k in dense:
                            if k in params:
                                state[k] = params[k].to(state[k].device, dtype=state[k].dtype)
                        self.trainer.model.load_state_dict(state)
                        logging.info(f"😈 Adaptive attacker: adopted the aggregated dense layers ({len(dense)} tensors).")
                    else:
                        logging.info("😈 Malicious: Sync done. Discarding model.")
                else:
                    logging.info("🔄 Applying aggregated model parameters...")
                    self.trainer.set_model_parameters(params)
                    logging.info("✅ Model parameters updated successfully.")
                    await self._apply_scheduled_head_reset()
                    await self._resend_unlearn_hint()
            else:
                logging.warning(f"⚠️ Aggregation returned None - model NOT updated in round {self.round}")
        except asyncio.TimeoutError:
            logging.warning(f"⏰ TIMEOUT in Round {self.round}. Proceeding.")
        except Exception as e:
            logging.error(f"Error during aggregation: {e}")


    RESET_ANNOUNCE_WAIT_ROUNDS = 5  # how long to wait for a neighbour's reset announcement before accepting it again

    async def _announce_head_reset(self):
        """Tell direct neighbours the round of this node's reset. Nodes that receive the hint late reset a round or
        two after the agreed one (round skew; 20-node pilot: resets at rounds 40-42), and their pre-reset models,
        labelled after the receiver's own reset round, re-injected the backdoor (ASR 8% -> 19-35%)."""
        try:
            neighbors = await self.cm.get_addrs_current_connections(only_direct=True, myself=False)
            msg = self.cm.create_message("control", "head_reset_done", log=json.dumps({"round": int(self.round)}))
            for n in neighbors:
                asyncio.create_task(self.cm.send_message(n, msg))
        except Exception as e:
            logging.warning(f"[Unlearn-v12] Could not announce the head reset: {e}")

    async def _control_head_reset_done_callback(self, source, message):
        try:
            raw = getattr(message, "log", "")
            raw = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            self._neighbor_reset_round[source] = int(json.loads(raw)["round"])
            # A neighbour that reset is clean: if this node holds (or later receives) the honeypot role it must not
            # send it the bait, which would re-teach the target association to a cleaned model (single-attacker
            # HPv12 r3: after a spurious resume the pivoting honeypot baited the reset network, X-ASR 0% -> 20-60%).
            # Attackers never apply nor announce the reset, so they keep receiving the bait and stay detectable.
            self.honeypot_no_bait.add(source)
        except Exception as e:
            logging.warning(f"[Unlearn-v12] Bad head_reset_done message from {source}: {e}")

    def _reset_update_thresholds(self):
        """Per-neighbour minimum update round after this node's reset: a neighbour that announced its reset at
        round r is accepted from round r + 1; one that has not announced yet is held back for
        RESET_ANNOUNCE_WAIT_ROUNDS (then accepted from the agreed round on, as before)."""
        applied = self._head_reset_applied_round
        if applied is None:
            return None
        waiting = int(self.round or 0) <= applied + self.RESET_ANNOUNCE_WAIT_ROUNDS
        thresholds = {n: r + 1 for n, r in self._neighbor_reset_round.items()}
        return _ResetThresholds(thresholds, default=(10**9 if waiting else applied + 1))

    def _local_head_reset_seed(self):
        """The honeypot's shared seed; the "no_sync" ablation gives every node its own seed instead."""
        if "no_sync" in self._strategy_flags():
            import zlib
            return (int(self._head_reset_seed) + zlib.crc32(str(self.addr).encode())) % (2**31)
        return self._head_reset_seed

    async def _apply_scheduled_head_reset(self):
        """v12: the synchronized head reset runs after this node's aggregation of the agreed round, so the
        next models exchanged are all post-reset; the aggregator then drops neighbour updates from before it."""
        if not self._head_reset_scheduled or self._head_reset_round is None or self.round < self._head_reset_round:
            return
        from nebula.core import unlearning_v11 as v11
        self._head_reset_scheduled = False
        if await v11.synchronized_head_reset(self, self._local_head_reset_seed(), deep="shallow_reset" not in self._strategy_flags(), full=self._head_reset_depth == "full"):
            self._head_reset_applied_round = self.round
            logging.warning(f"[Unlearn-v12] Scheduled head reset applied at the end of round {self.round} "
                            f"(agreed round {self._head_reset_round}).")
            await self._announce_head_reset()

    def print_round_information(self):
        print_msg_box(
            msg=f"Round {self.round} of {self.total_rounds} started.",
            indent=2,
            title="Round information",
        )

    async def learning_cycle_finished(self):
        current_round = await self.get_round()
        if not current_round or not self.total_rounds:
            return False
        else:
            return current_round >= self.total_rounds

    async def resolve_missing_updates(self):
        """
        Delegates the resolution strategy for missing updates to the current role behavior.

        This function is called when the node receives no model updates from neighbors
        and needs to apply a fallback strategy depending on its role (e.g., using default weights
        if aggregator, or local model if trainer).

        Returns:
            The result of the role-specific resolution strategy.
        """
        logging.info(f"Using Role behavior: {self.rb.get_role_name()} conflict resolve strategy")
        return await self.rb.resolve_missing_updates()

    async def update_self_role(self):
        """
        Checks whether a role update is required and performs the transition if necessary.

        If a new role has been assigned (i.e., self.rb.update_role_needed() is True),
        this function updates the role behavior accordingly and notifies the source
        that initiated the role transfer, if applicable.

        It logs the role change and spawns an async task to send a control message
        acknowledging the update to the initiating node.

        Raises:
            Any exceptions from change_role_behavior or communication logic.
        """
        if await self.rb.update_role_needed():
            logging.info("Starting Role Behavior modification...")
            from_role = self.rb.get_role_name()
            next_role = await self.rb.get_next_role()
            source_to_notificate = await self.rb.get_source_to_notificate()
            self._role_behavior: RoleBehavior = change_role_behavior(self.rb, next_role, self, self.config)

            # Apply pending state if exists (for Honeypot transfer)
            if next_role == Role.HONEYPOT:
                 self.has_served_as_honeypot = False
                 if hasattr(self, "_pending_honeypot_state") and self._pending_honeypot_state:
                     if hasattr(self._role_behavior, "manager"):
                         transfer_source = self._role_behavior.manager.import_state(self._pending_honeypot_state)
                         if transfer_source:
                             if hasattr(self._role_behavior, "set_transfer_source"):
                                 self._role_behavior.set_transfer_source(transfer_source)
                             else:
                                 self._role_behavior._honeypot_transfer_source = transfer_source
                             logging.info(f"[Engine] ✅ Transfer source assigned to role_behavior: {transfer_source}")
                         # Reset detection history to give neighbors a fresh start
                         if hasattr(self._role_behavior, '_detection_history'):
                             self._role_behavior._detection_history.clear()
                             logging.info("[Engine] 🔄 Detection history reset - giving neighbors fresh start")
                         logging.info("🍯  Honeypot State Imported from pending state.")
                     self._pending_honeypot_state = None

                 if hasattr(self._role_behavior, "set_previous_honeypot_node") and source_to_notificate:
                      self._role_behavior.set_previous_honeypot_node(source_to_notificate)

            to_role = self.rb.get_role_name()
            logging.info(f"Role behavior changing from: {from_role} to {to_role}")
            self.config.participant["device_args"]["role"] = to_role

            # --- FIX: Synchronize malicious flag for Frontend and Logic ---
            if to_role == "malicious":
                 self.config.participant["device_args"]["malicious"] = True
                 self._is_malicious = True
                 # We don't destroy reputation here, but we might want to stop reporting?
            else:
                 self.config.participant["device_args"]["malicious"] = False
                 self._is_malicious = False

                 # Initialize Reputation if we are becoming BENIGN and don't have it yet
                 reputation_enabled = self.config.participant.get("defense_args", {}).get("reputation", {}).get("enabled", False)
                 honeypot_active = self.config.participant.get("defense_args", {}).get("honeypot", {}).get("enabled", False)

                 if (reputation_enabled or honeypot_active) and not hasattr(self, "_reputation"):
                     logging.info(f"🛡️  Initializing Reputation System for reformed node: {to_role}")
                     try:
                         self._reputation = Reputation(engine=self, config=self.config)
                         # Trigger setup immediately if needed
                         if hasattr(self._reputation, "setup"):
                             asyncio.create_task(self._reputation.setup())
                         # Register callbacks if not already done? They are usually registered in __init__
                         # but we might need to verify if Engine registers them.
                         # Engine registers callbacks in __init__ -> register_rep_callbacks.
                         # We are already running, so callbacks might be registered but handling nothing because _reputation was None?
                         # Check _reputation_share_table_callback
                     except Exception as e:
                         logging.error(f"Failed to initialize Reputation for reformed node: {e}")
            # --------------------------------------------------

            if source_to_notificate:
                logging.info(f"Sending role modification ACK to transferer: {source_to_notificate}")
                if to_role == "honeypot":
                    final_handover_id = getattr(self, "_incoming_honeypot_handover_id", None)
                    log_payload = (
                        f"HONEYPOT_FINAL_ACK:{final_handover_id}"
                        if final_handover_id else
                        "HONEYPOT_FINAL_ACK"
                    )
                    message = self.cm.create_message("control", "leadership_transfer_ack", log=log_payload)
                    self._incoming_honeypot_handover_id = None
                else:
                    message = self.cm.create_message("control", "leadership_transfer_ack")
                asyncio.create_task(self.cm.send_message(source_to_notificate, message))

        else:
            # Handle Redundant Role Transfers (e.g. Honeypot -> Honeypot)
            # If we receive a transfer for the role we already have, we MUST ACK it to stop the sender.
            source_to_notificate = await self.rb.get_source_to_notificate()
            if source_to_notificate:
                next_role = await self.rb.get_next_role()
                current_role_enum = self.rb.get_role()

                if next_role == current_role_enum:
                    logging.info(f"Received redundant role transfer notification from {source_to_notificate}. Current: {current_role_enum}. Sending ACK.")

                    # Apply pending state if exists (Honeypot Refresh)
                    if current_role_enum == Role.HONEYPOT and hasattr(self, "_pending_honeypot_state") and self._pending_honeypot_state:
                        if hasattr(self._role_behavior, "manager"):
                            try:
                                transfer_source = self._role_behavior.manager.import_state(self._pending_honeypot_state)
                                if transfer_source:
                                    if hasattr(self._role_behavior, "set_transfer_source"):
                                        self._role_behavior.set_transfer_source(transfer_source)
                                    else:
                                        self._role_behavior._honeypot_transfer_source = transfer_source
                                    logging.info(f"[Engine] ✅ Transfer source assigned to role_behavior: {transfer_source}")
                                # Reset detection history to give neighbors a fresh start
                                if hasattr(self._role_behavior, '_detection_history'):
                                    self._role_behavior._detection_history.clear()
                                    logging.info("[Engine] 🔄 Detection history reset - giving neighbors fresh start")
                                logging.info("🍯  Honeypot State Refreshed from pending state (Redundant Transfer).")
                            except Exception as e:
                                logging.error(f"Failed to import pending honeypot state: {e}")
                        self._pending_honeypot_state = None

                    logging.info(f"Sending role modification ACK to transferer: {source_to_notificate}")
                    if current_role_enum == Role.HONEYPOT:
                        final_handover_id = getattr(self, "_incoming_honeypot_handover_id", None)
                        log_payload = (
                            f"HONEYPOT_FINAL_ACK:{final_handover_id}"
                            if final_handover_id else
                            "HONEYPOT_FINAL_ACK"
                        )
                        message = self.cm.create_message("control", "leadership_transfer_ack", log=log_payload)
                        self._incoming_honeypot_handover_id = None
                    else:
                        message = self.cm.create_message("control", "leadership_transfer_ack")
                    asyncio.create_task(self.cm.send_message(source_to_notificate, message))

    async def _learning_cycle(self):
        """
        Main asynchronous loop for executing the Federated Learning process across multiple rounds.
        """
        while self.round is not None and self.round < self.total_rounds:
            async with self._round_in_process_lock:
                # CRITICAL: DO NOT clear deduplication entries every round!
                # If a flood message is slower than the round switch, it gets re-processed
                # as a "new" message, creating a broadcast storm (Reset Storm).
                # These sets should grow or use a TTL, but clearing every round is WRONG.
                # self._processed_block_neighbor_floods.clear()
                # self._processed_model_reset_floods.clear()

                # Cleanup older entries periodically if needed (not every single round)
                if self.round % 50 == 0:
                    self._processed_block_neighbor_floods.clear()
                    self._processed_model_reset_floods.clear()

                current_time = time.time()
                print_msg_box(
                    msg=f"Round {self.round} of {self.total_rounds - 1} started (max. {self.total_rounds} rounds)",
                    indent=2,
                    title="Round information",
                )

                # --- COORDINATED RESET CHECK ---
                if self._pending_reset_round is not None and self.round >= self._pending_reset_round:
                    logging.warning(f"🔄 Executing COORDINATED RESET at Round {self.round} (Target reached).")
                    await self.reinitialize_model()
                    self._pending_reset_round = None
                # ------------------------------

                # FIX: Ensure any pending role changes (e.g. from Honeypot Transfer while locked) are applied
                await self.update_self_role()

                logging.info(f"Federation nodes: {self.federation_nodes}")
                # Asumiendo que self.cm es el CommunicationsManager (en versiones anteriores solía ser self.network_manager)
                await self.update_federation_nodes(
                    await self.cm.get_addrs_current_connections(only_direct=True, myself=True)
                )
                expected_nodes = await self.rb.select_nodes_to_wait()
                rse = RoundStartEvent(self.round, current_time, expected_nodes)
                await EventManager.get_instance().publish_node_event(rse)
                self.trainer.on_round_start()
                logging.info(f"Expected nodes: {expected_nodes}")
                direct_connections = await self.cm.get_addrs_current_connections(only_direct=True)
                undirected_connections = await self.cm.get_addrs_current_connections(only_undirected=True)

                logging.info(f"Direct connections: {direct_connections} | Undirected connections: {undirected_connections}")
                logging.info(f"[Role {self.rb.get_role_name()}] Starting learning cycle...")

                # NEW: Apply Warmup LR Boost if active
                if self._warmup_rounds > 0:
                    base_lr = self.config.participant.get("training_args", {}).get("learning_rate")
                    if base_lr is None:
                        base_lr = getattr(self.trainer.model, "learning_rate", 0.01)
                    # RCA 18:12 (Phase 18): Removing the 3.0x multiplier.
                    # Post-reset randomized models collapse with high LR. Matching Round 0 behavior.
                    warmup_lr = base_lr * 1.0
                    logging.info(f"🚀 Warmup Round ({self._warmup_rounds} left). Using standard LR: {warmup_lr}")
                    self.trainer.update_model_learning_rate(warmup_lr)
                elif self._recovery_rounds > 0:
                    # ENHANCED SHOCK TRAINING (Point 1 & 2):
                    # Only active if No Global Reset was chosen.
                    base_lr = self.config.participant.get("training_args", {}).get("learning_rate")
                    if base_lr is None:
                        base_lr = getattr(self.trainer.model, "learning_rate", 0.01)

                    # 1. Decaying LR Boost Schedule
                    if self._recovery_rounds > 7:
                        multiplier = 5.0
                    elif self._recovery_rounds > 3:
                        multiplier = 3.0
                    else:
                        multiplier = 1.5

                    boosted_lr = base_lr * multiplier
                    logging.warning(f"🔥 [Enhanced Shock Training] Recovery Round ({self._recovery_rounds} left). Boosting LR to {boosted_lr} ({multiplier}x)")
                    self.trainer.update_model_learning_rate(boosted_lr)

                    # 2. Dynamic Batch Size Reduction (First 5 rounds of recovery)
                    if self._recovery_rounds > 5:
                        if self._original_batch_size is None:
                            self._original_batch_size = self.trainer.datamodule.batch_size

                        # Reduce BS to increase the number of weight updates per epoch
                        recovery_batch_size = max(self._original_batch_size // 2, 4)
                        if self.trainer.datamodule.batch_size != recovery_batch_size:
                            logging.warning(f"🔥 [Enhanced Shock Training] Reducing BATCH SIZE to {recovery_batch_size} (Original: {self._original_batch_size}) for faster clean gradient injection.")
                            self.trainer.datamodule.batch_size = recovery_batch_size
                    else:
                        # Revert Batch Size in the second half of recovery
                        if self._original_batch_size is not None and self.trainer.datamodule.batch_size != self._original_batch_size:
                            logging.info(f"✅ Reverting BATCH SIZE to original value ({self._original_batch_size}) for stabilization.")
                            self.trainer.datamodule.batch_size = self._original_batch_size

                    # 3. EPOCH BOOST (Standard)
                    _base_epochs = self.config.participant.get("training_args", {}).get("epochs", 1)
                    _recovery_epochs = max(_base_epochs * 3, 3)
                    logging.warning(f"🔥 [Shock Training] Boosting LOCAL EPOCHS to {_recovery_epochs} (3x) for this recovery round.")
                    self.trainer.set_epochs(_recovery_epochs)
                elif self._warmup_rounds == 0 or self._recovery_rounds == 0:
                     # Ensure we revert to normal LR and epochs after warmup or recovery
                     normal_lr = self.config.participant.get("training_args", {}).get("learning_rate")
                     if normal_lr is not None:
                         self.trainer.update_model_learning_rate(normal_lr)
                     elif hasattr(self.trainer.model, "learning_rate"):
                         self.trainer.update_model_learning_rate(self.trainer.model.learning_rate)

                     # Revert epochs to scenario default
                     _base_epochs = self.config.participant.get("training_args", {}).get("epochs", 1)
                     self.trainer.set_epochs(_base_epochs)
                     logging.info(f"✅ Recovery/Warmup complete. Reverting to {_base_epochs} epoch(s) and normal LR.")

                     # Revert batch size fail-safe
                     if self._original_batch_size is not None:
                         self.trainer.datamodule.batch_size = self._original_batch_size

                     if self._warmup_rounds == 0: self._warmup_rounds = -1
                     if self._recovery_rounds == 0: self._recovery_rounds = -1

                # --- FIX: Retry logic to prevent TimeoutError crash ---
                max_retries = 5
                for attempt in range(max_retries):
                    try:
                        await self.aggregator.update_federation_nodes(expected_nodes)
                        break
                    except asyncio.TimeoutError:
                        logging.warning(f"⚠️ Aggregator is busy (Lock Timeout). Retrying {attempt+1}/{max_retries}...")
                        await asyncio.sleep(2)
                    except Exception as e:
                        logging.error(f"❌ Unexpected error updating aggregator: {e}")
                        break
                # -----------------------------------------------------

                async with self._role_behavior_performance_lock:
                    await self.rb.extended_learning_cycle()

                current_time = time.time()
                ree = RoundEndEvent(self.round, current_time)
                await EventManager.get_instance().publish_node_event(ree)

                await self.get_round_lock().acquire_async()

                # --- HONEYPOT PIVOT LOGIC START ---
                # DISABLED: Conflict with noderole.py intelligent logic
                # if hasattr(self.rb, "get_role") and hasattr(self._role_behavior, "manager"):
                #      current_role_val = self.rb.get_role().value if hasattr(self.rb.get_role(), "value") else str(self.rb.get_role())

                #      if current_role_val == "honeypot":
                #          try:
                #              target_node = self._role_behavior.manager.decide_pivot_target(
                #                  self._reputation,
                #                  my_id=self.addr,
                #                  threshold_trust=0.0
                #              )
                #              if target_node:
                #                  logging.info(f"🍯  Honeypot decided to pivot to {target_node} to audit suspicious activity.")
                #                  state_package = self._role_behavior.manager.export_state()
                #                  msg_payload = "HONEYPOT_TRANSFER:" + json.dumps(state_package)
                #                  message = self.cm.create_message("control", "leadership_transfer", log=msg_payload)
                #                  asyncio.create_task(self.cm.send_message(target_node, message))
                #                  self._waiting_honeypot_handover = True
                #                  logging.info("⏳  Honeypot invitation sent. Waiting for ACK from successor before retiring.")
                #          except Exception as e:
                #              logging.error(f"Error during Honeypot Pivot check: {e}")
                # --- HONEYPOT PIVOT LOGIC END ---

                print_msg_box(
                    msg=f"Round {self.round} of {self.total_rounds - 1} finished (max. {self.total_rounds} rounds)",
                    indent=2,
                    title="Round information",
                )

                self._maybe_save_checkpoint()
                await self._check_reseed_verification()
                await self._check_unlearning_watch()
                await self._honeypot_audit_round()

                self.trainer.on_round_end()

                # NEW: Decrement warmup rounds
                if self._warmup_rounds > 0:
                    self._warmup_rounds -= 1
                    if self._warmup_rounds == 0:
                        logging.warning("✨ Warmup Phase COMPLETE. Reverting to normal learning rate next round.")

                # NEW: Decrement recovery rounds
                if self._recovery_rounds > 0:
                    self._recovery_rounds -= 1
                    if self._recovery_rounds == 0:
                        logging.warning("✨ Recovery Phase (Shock Training) COMPLETE. Reverting to normal learning rate next round.")

                # --- 🛑 BARRERA DE SINCRONIZACIÓN ROBUSTA 🛑 ---
                logging.info(f"🚧 Waiting for neighbors to finish round {self.round}...")
                barrier_start_time = time.time()

                while True:
                    # FIX: Force Timeout to prevent Deadlock if neighbors crash/lag
                    # Retrieve timeout from config, default to 60s (increased from 30s to reduce drift)
                    sync_timeout = 60
                    if hasattr(self, 'config') and hasattr(self.config, 'participant'):
                        sync_timeout = self.config.participant.get("aggregator_args", {}).get("sync_timeout", 60)

                    if time.time() - barrier_start_time > sync_timeout:
                        logging.warning(f"⚠️ Synchronization Barrier TIMEOUT (Round {self.round}) after {sync_timeout}s. Proceeding forcefully.")
                        break

                    if hasattr(self.cm, 'connections'):
                        connections = list(self.cm.connections.values())

                        # NEW: Exclude permanently blocked nodes from the synchronization barrier
                        # This prevents the engine from hanging while waiting for a node we just kicked.
                        permanent_blacklist = set()
                        if hasattr(self, '_reputation') and hasattr(self._reputation, 'permanently_blocked'):
                            permanent_blacklist = self._reputation.permanently_blocked

                        active_neighbors = []
                        for c in connections:
                            if not c.active: continue

                            # CRITICAL FIX: The permanent_blacklist might contain the peer_id or the network address (IP:PORT)
                            # Reputation system usually stores IP:PORT, while engine sees both.
                            c_id = getattr(c, 'peer_id', getattr(c, 'node_id', None))
                            c_addr = getattr(c, 'addr', None)

                            if (c_id is not None and c_id in permanent_blacklist) or \
                               (c_addr is not None and c_addr in permanent_blacklist):
                                continue # Skip blocked nodes

                            active_neighbors.append(c)
                    else:
                        active_neighbors = []

                    if not active_neighbors:
                        logging.warning("⚠️ No neighbors visible or all blocked. Proceeding forcefully.")
                        break

                    # Verificar rondas usando getattr para evitar crashes si falta el atributo
                    neighbors_ready = all(
                        (getattr(c, 'round', -1) >= self.round) or (self.round == 0 and getattr(c, 'round', -1) == -1)
                        for c in active_neighbors
                    )

                    if neighbors_ready:
                        logging.info("✅ All neighbors match current round. Advancing.")
                        break
                    else:
                        # Log seguro que no crashea si falta peer_id o round
                        laggards = []
                        for c in active_neighbors:
                            c_round = getattr(c, 'round', -1)
                            # Aceptamos round -1 si estamos en round 0
                            if c_round < self.round and not (self.round == 0 and c_round == -1):
                                # Intentamos obtener el ID de varias formas
                                c_id = getattr(c, 'peer_id', getattr(c, 'node_id', 'UnknownID'))
                                laggards.append(f"{c_id}(R{c_round})")

                        if laggards:
                            logging.info(f"⏳ Waiting for lagging neighbors: {laggards} (My Round: {self.round})")

                        try:
                            if hasattr(self.cm, 'send_sync_signal'):
                                await self.cm.send_sync_signal(specific_round=self.round)
                        except Exception as e:
                            pass

                        await asyncio.sleep(2)
                # ----------------------------------------------------

                self.round += 1
                self.config.participant["federation_args"]["round"] = (
                    self.round
                )
                await self.get_round_lock().release_async()

        self.trainer.on_learning_cycle_end()
        await self.trainer.test()
        await self._shutdown_protocol()

    async def _shutdown_protocol(self):
        logging.info("Starting graceful shutdown process...")

        # 1.- Publish Experiment Finish Event to the last update on modules
        logging.info("Publishing Experiment Finish Event...")
        efe = ExperimentFinishEvent()
        await EventManager.get_instance().publish_node_event(efe)

        # 2.- Log finish message
        print_msg_box(
            msg=f"FL process has been completed successfully (max. {self.total_rounds} rounds reached)",
            indent=2,
            title="End of the experiment",
        )
        # Report
        if self.config.participant["scenario_args"]["controller"] != "nebula-test":
            try:
                result = await self.reporter.report_scenario_finished()
                if result:
                    logging.info("📝  Scenario finished reported successfully")
                    await self.reporter.stop()
                else:
                    logging.error("📝  Error reporting scenario finished")
            except Exception as e:
                logging.exception(f"📝  Error during scenario finish report: {e}")

        # Call centralized shutdown
        await self.shutdown()
        return

    async def shutdown(self):
        logging.info("🚦 Engine shutdown initiated")

        # Stop addon services first
        try:
            await self._addon_manager.stop_additional_services()
        except Exception as e:
            logging.exception("Error stopping add-ons: %s", e)

        # Stop reporter
        try:
            await self._reporter.stop()
        except Exception as e:
            logging.exception("Error stopping reporter: %s", e)

        # Stop communications manager (includes forwarder, discoverer, propagator, ECS)
        try:
            await self.cm.stop()
        except Exception as e:
            logging.exception("Error stopping communications manager: %s", e)

        # Stop situational awareness
        try:
            if self.sa:
                await self.sa.stop()
        except Exception as e:
            logging.exception("Error stopping situational awareness: %s", e)

        # Task cleanup with improved handling
        logging.info("Starting graceful task cleanup...")
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]

        if tasks:
            logging.info(f"Found {len(tasks)} remaining tasks to clean up")
            for task in tasks:
                logging.info(f"  • Task: {task.get_name()} - {task}")
                logging.info(f"  • State: {task._state} - Done: {task.done()} - Cancelled: {task.cancelled()}")

            # Wait for tasks to complete naturally with shorter timeout
            try:
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=3)
            except asyncio.CancelledError:
                logging.warning(
                    "Timeout reached during task cleanup (CancelledError); proceeding with shutdown anyway."
                )
                # Do not re-raise, just continue
            except TimeoutError:
                logging.warning("Some tasks did not complete in time, forcing cancellation...")
                for task in tasks:
                    if not task.done():
                        task.cancel()
                # Wait a bit more for cancellations to take effect
                try:
                    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=2)
                except asyncio.CancelledError:
                    logging.warning(
                        "Timeout reached during forced cancellation (CancelledError); proceeding with shutdown anyway."
                    )
                    # Do not re-raise, just continue
                except TimeoutError:
                    logging.warning("Some tasks still not responding to cancellation")
                    # Final aggressive cleanup - cancel all remaining tasks
                    remaining_tasks = [
                        t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()
                    ]
                    if remaining_tasks:
                        logging.warning(f"Forcing cancellation of {len(remaining_tasks)} remaining tasks")
                        for task in remaining_tasks:
                            task.cancel()
                        try:
                            await asyncio.wait_for(asyncio.gather(*remaining_tasks, return_exceptions=True), timeout=1)
                        except asyncio.CancelledError:
                            logging.warning(
                                "Timeout reached during final forced cancellation (CancelledError); proceeding with shutdown anyway."
                            )
                            # Do not re-raise, just continue
                        except TimeoutError:
                            logging.exception("Some tasks still not responding to forced cancellation")
            # Proceed anyway after all cancellation attempts
            logging.warning("Proceeding with shutdown even if some tasks are still pending/cancelled.")
        else:
            logging.info("No remaining tasks to clean up.")

        logging.info("✅ Engine shutdown complete")

        # Kill Docker container if running in Docker
        if self.config.participant["scenario_args"]["deployment"] == "docker":
            try:
                docker_id = socket.gethostname()
                logging.info(f"📦  Removing docker container with ID {docker_id}")
                container = self.client.containers.get(docker_id)
                container.remove(force=True)
                logging.info(f"📦  Successfully removed docker container {docker_id}")
            except Exception as e:
                logging.exception(f"📦  Error removing Docker container {docker_id}: {e}")
                # Try to force kill the container as last resort
                try:
                    import subprocess

                    subprocess.run(["docker", "rm", "-f", docker_id], check=False)
                    logging.info(f"📦  Forced removal of container {docker_id} via subprocess")
                except Exception as sub_e:
                    logging.exception(f"📦  Failed to force remove container {docker_id}: {sub_e}")

    async def _control_block_neighbor_callback(self, source, message):
        """
        Recibe orden del Honeypot para aislar a un nodo atacante.

        El payload puede venir en dos formatos por compatibilidad: un string plano con
        solo el attacker_id (formato legacy), o un JSON estructurado que además incluye
        honey_map/patch_size para que este nodo pueda reconstruir localmente el trap
        dataset D^(t)_trap y aplicar unlearning guiado por honeypot (ver sanitization_strategy).
        """
        try:
            raw_log = getattr(message, "log", "")
            raw_log = raw_log.decode('utf-8') if isinstance(raw_log, bytes) else str(raw_log)

            attacker_id = raw_log
            honey_map = None
            patch_size = 4
            verified_round = None
            local_streak_required = 4
            dominant_target = None
            contamination_rounds = None
            try:
                payload = json.loads(raw_log)
                if isinstance(payload, dict) and payload.get("type") == "block_neighbor":
                    attacker_id = payload.get("attacker_id", "")
                    honey_map = payload.get("honey_map")
                    # JSON round-trips dict keys to strings (honey_map is built with int labels
                    # in noderole_broken.py, then json.dumps'd into this payload); detector.check()
                    # looks up `y_real in honey_map` with an int label, so string keys make every
                    # lookup miss, dumping everything into the "suspicious, untracked" branch and
                    # leaving suspicious_targets empty despite suspicious_count > 0 — crashing
                    # unlearn_honeypot_guided with "max() arg is an empty sequence" (observed
                    # CIFAR10 p=0.2 2026-10-02, node 0). Restore int keys here, once, for every
                    # strategy that consumes honey_map downstream.
                    if isinstance(honey_map, dict):
                        honey_map = {int(k): v for k, v in honey_map.items()}
                    patch_size = payload.get("patch_size", 4)
                    verified_round = payload.get("verified_round")
                    local_streak_required = payload.get("local_streak_required") or 4
                    dominant_target = payload.get("dominant_target")
                    contamination_rounds = payload.get("contamination_rounds")
                    self._cleanup_set = set(payload.get("cleanup_set") or ())
                    if payload.get("head_reset_seed") is not None:
                        self._head_reset_seed = int(payload["head_reset_seed"])
                    if payload.get("head_reset_depth"):
                        self._head_reset_depth = payload["head_reset_depth"]
                    if payload.get("head_reset_round") is not None:
                        self._head_reset_round = int(payload["head_reset_round"])
                    if payload.get("trigger") and self._recovered_trigger is None:
                        from nebula.core.unlearning_v11 import trigger_from_payload
                        self._recovered_trigger = trigger_from_payload(payload["trigger"])
                        logging.warning(f"[Unlearn-v11] Received recovered trigger (target {self._recovered_trigger['target']}, "
                                        f"inversion ASR {self._recovered_trigger.get('asr')}).")
            except (json.JSONDecodeError, TypeError):
                pass  # Legacy plain-string payload: attacker_id already set above.

            if attacker_id == self.addr:
                self._named_as_attacker = True
            if attacker_id and attacker_id != self.addr:
                self._convicted_attacker = attacker_id
                # KILL ORDERs are unauthenticated: the sender just needs to currently hold the
                # honeypot role, which can be acquired by a suspect node if the pivot guard fails
                # (see _pivot_to's carrier_suspect check). As a second line of defense, refuse an
                # order that names as attacker a node THIS node has itself already verified BENIGN
                # — a legitimate honeypot would not contradict settled local evidence, so this
                # catches a forged order without needing to authenticate `source` itself.
                target_state = (getattr(self, "rb", None) and getattr(self.rb, "manager", None)
                                and self.rb.manager.neighbor_tracking.get(attacker_id, {})) or {}
                if target_state.get("status") == "BENIGN":
                    logging.error(
                        f"🚫 Ignoring KILL ORDER from {source}: names {attacker_id} as attacker, but "
                        f"this node already verified it BENIGN (round {target_state.get('verified_round')}). "
                        "Likely a forged order from a compromised/suspect honeypot pivot."
                    )
                    return
                logging.warning(f"🛡️ SECURITY ALERT received from {source}. Blocking data from {attacker_id} (Connection kept open).")

                # FIX: User requested NOT to block connection, but ignore data.
                if hasattr(self, "_reputation") and hasattr(self._reputation, "force_block"):
                    self._reputation.force_block(attacker_id)
                else:
                    logging.warning("Reputation module missing. Falling back to blacklist.")
                    self.blacklist.add(attacker_id)

                # self.blacklist.add(attacker_id) # DISABLED BY USER CONFIG

                # Opcional: Cortar conexión física si quieres ser agresivo
                # await self.cm.disconnect(attacker_id)

                # KILL ORDERs are re-sent for delivery durability; recover only once per attacker.
                if not hasattr(self, "_unlearning_done_for"):
                    self._unlearning_done_for = set()
                if honey_map and attacker_id not in self._unlearning_done_for:
                    self._unlearning_done_for.add(attacker_id)
                    # Relay first so the whole network recovers in the same round (v12 resets must be synchronized).
                    await self._forward_unlearn_hint(
                        attacker_id, honey_map, patch_size, verified_round,
                        local_streak_required, dominant_target, contamination_rounds,
                        exclude={source, attacker_id},
                    )
                    await self._maybe_run_unlearning(
                        honey_map, patch_size,
                        verified_round=verified_round,
                        local_streak_required=local_streak_required,
                        dominant_target=dominant_target,
                        contamination_rounds=contamination_rounds,
                    )
        except Exception as e:
            logging.error(f"Error processing block order: {e}")

    async def _honeypot_compliant_rate(self, honey_map: dict, patch_size: int = 4, probe_size: int = 256):
        """Backdoor-signature rate of THIS node's current model, measured with the honeypot's own
        detector on this node's local data wrapped with the broadcast honey_map/trigger (same probe
        as the Phase 4 watch). Returns None if it cannot be measured."""
        try:
            import torch
            from nebula.addons.honeypot.dataset import HoneyDataset
            from nebula.addons.honeypot.detector import HoneyDetector

            model = self.trainer.model
            device = next(model.parameters()).device
            base = self._local_train_set()
            probe_set = torch.utils.data.Subset(
                HoneyDataset(base, honey_map, patch_size=patch_size, injection_ratio=1.0),
                self._class_balanced_indices(base),
            )
            loader = torch.utils.data.DataLoader(probe_set, batch_size=len(probe_set), shuffle=False)
            inputs, labels = next(iter(loader))
            was_training = model.training
            _, _, compliant_rate, _, _, _ = HoneyDetector(patch_size=patch_size).check(
                model, (inputs.to(device), labels.to(device)), honey_map
            )
            if was_training:
                model.train()
            return compliant_rate
        except Exception as e:
            logging.warning(f"[Engine] Could not measure honeypot compliant_rate: {e}")
            return None

    # Second-hop propagation of honeypot-guided unlearning. Was OFF after v5 (its gate read the bait
    # and the label skew as contamination); re-enabled once both were fixed (honeypot_no_bait, the
    # class-balanced probe) and the receivers go through the same severity policy as the victims.
    # Evidence (CIFAR10 p=0.2, HoneypotGuided-v5 r1/r2): the second-hop nodes measured clean in 5 of
    # 6 checks (0-3.5% signature); the only positive (node 6, 12%) was a neighbour of the honeypot that
    # had absorbed its bait, and unlearning it cost the non-victims F1. With fast conviction the attack
    # residue does not spread beyond the attacker's direct neighbours; the recurrence on the victim
    # was caused by the honeypot's own bait, fixed via honeypot_no_bait.
    UNLEARN_HINT_ENABLED = True

    async def _forward_unlearn_hint(self, attacker_id, honey_map, patch_size, verified_round,
                                    local_streak_required, dominant_target, contamination_rounds,
                                    exclude=frozenset(), ttl=None):
        """Honeypot-guided only: after cleaning itself, a victim forwards the honey_map one hop to
        its own neighbours, which aggregated the victim's model during the contamination window.

        Only the attacker's direct neighbours receive the KILL ORDER, but the poison has already
        spread one hop further through ordinary FedAvg by the time it is convicted. Those second-hop
        nodes are never cleaned by any baseline, and keep re-contaminating the victim they aggregate
        with. Observed CIFAR10 p=0.2 2026-10-10 (HoneypotGuided-v4, node 0): after a clean first
        correction, the watch measured the signature back at 14-30% on every following round and
        had to re-trigger twice, because node 0's other neighbours (5 and 9) were still carrying it.
        Receivers do NOT clean blindly: each one first measures its own model with the honeypot's
        detector (see _control_unlearn_hint_callback) and only unlearns if it is actually
        contaminated, so uncontaminated nodes pay no cost.
        """
        if not self.UNLEARN_HINT_ENABLED or "no_propagation" in self._strategy_flags():
            return
        if ttl is None:
            # v12 floods the network (the backdoor is already everywhere by conviction); otherwise one hop.
            ttl = 10 if "head_reset" in self._strategy_flags() else 0
        if ttl < 0:
            return
        if self._get_sanitization_strategy() != "honeypot_guided" or not honey_map:
            return
        if "head_reset" in self._strategy_flags() and getattr(self, "_hint_resend_args", None) is None:
            # Remember the hint so _resend_unlearn_hint can repeat it to neighbours that have not announced their
            # reset yet: a single flood is lost on links that are down at that moment (LO10x2 HPv12 r3, 2026-12-06:
            # only 4 of 9 honest nodes received it).
            self._hint_resend_args = (attacker_id, honey_map, patch_size, verified_round, local_streak_required,
                                      dominant_target, contamination_rounds)
            self._hint_resend_until = int(self._head_reset_round or self.round or 0) + self.HINT_RESEND_ROUNDS
        try:
            neighbors = await self.cm.get_addrs_current_connections(only_direct=True, myself=False)
            targets = [n for n in neighbors if n not in exclude and n != self.addr]
            if not targets:
                return
            content = json.dumps({
                "type": "unlearn_hint",
                "attacker_id": attacker_id,
                "honey_map": honey_map,
                "patch_size": patch_size,
                "verified_round": verified_round,
                "local_streak_required": local_streak_required,
                "dominant_target": dominant_target,
                "contamination_rounds": contamination_rounds,
                "cleanup_set": sorted(set(getattr(self, "_cleanup_set", ()) or ()) | {self.addr}),
                "head_reset_seed": self._head_reset_seed,
                "head_reset_round": self._head_reset_round,
                "head_reset_depth": self._head_reset_depth,
                "ttl": ttl,
                "trigger": (__import__("nebula.core.unlearning_v11", fromlist=["x"]).trigger_to_payload(self._recovered_trigger)
                            if self._recovered_trigger else None),
            }, sort_keys=True)
            # Nodes asked to check themselves are being cleaned, not audited: no bait to them (only
            # has an effect when this node is the honeypot).
            self.honeypot_no_bait.update(targets)
            msg = self.cm.create_message("control", "unlearn_hint", log=content)
            for n in targets:
                asyncio.create_task(self.cm.send_message(n, msg))
            logging.warning(f"[Engine] 📨 Forwarded honeypot unlearning hint (attacker {attacker_id}) to {targets}.")
        except Exception as e:
            logging.warning(f"[Engine] Could not forward unlearning hint: {e}")

    HINT_RESEND_ROUNDS = 10  # rounds after the agreed reset round during which the hint is repeated

    async def _resend_unlearn_hint(self):
        """Called once per round: repeat the hint to direct neighbours that have not announced their reset. Receivers
        that already processed it ignore it (_unlearning_done_for); a node that missed it gets it once its link is
        back and, being past the agreed round, resets on receipt."""
        args = getattr(self, "_hint_resend_args", None)
        if not args or int(self.round or 0) > getattr(self, "_hint_resend_until", -1):
            return
        attacker_id = args[0]
        exclude = {attacker_id, self.addr} | set(self._neighbor_reset_round.keys())
        try:
            neighbors = await self.cm.get_addrs_current_connections(only_direct=True, myself=False)
        except Exception:
            return
        pending = [n for n in neighbors if n not in exclude]
        if not pending:
            return
        logging.info(f"[Unlearn-v12] Re-sending the unlearning hint to neighbours without reset announcement: {pending}")
        await self._forward_unlearn_hint(*args, exclude=exclude, ttl=10)

    async def _control_unlearn_hint_callback(self, source, message):
        """Second-hop receiver of a honeypot unlearning hint: clean only if verifiably contaminated."""
        try:
            raw = getattr(message, "log", "")
            raw = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            payload = json.loads(raw)
            if not isinstance(payload, dict) or payload.get("type") != "unlearn_hint":
                return
            attacker_id = payload.get("attacker_id")
            if attacker_id == self.addr:
                self._named_as_attacker = True  # keeps a falsely accused honeypot from raising a 2nd false alarm
            if not attacker_id or attacker_id == self.addr:
                return
            if not hasattr(self, "_unlearning_done_for"):
                self._unlearning_done_for = set()
            if attacker_id in self._unlearning_done_for:
                return
            honey_map = payload.get("honey_map")
            if not isinstance(honey_map, dict):
                return
            honey_map = {int(k): v for k, v in honey_map.items()}
            patch_size = payload.get("patch_size", 4)

            self._unlearning_done_for.add(attacker_id)
            # Do not reseed from nodes that are themselves being cleaned.
            self._cleanup_set = set(payload.get("cleanup_set") or ()) | {attacker_id}
            self._convicted_attacker = attacker_id
            if payload.get("head_reset_seed") is not None:
                self._head_reset_seed = int(payload["head_reset_seed"])
            if payload.get("head_reset_depth"):
                self._head_reset_depth = payload["head_reset_depth"]
            if payload.get("head_reset_round") is not None:
                self._head_reset_round = int(payload["head_reset_round"])
            if payload.get("trigger") and self._recovered_trigger is None:
                from nebula.core.unlearning_v11 import trigger_from_payload
                self._recovered_trigger = trigger_from_payload(payload["trigger"])
            ttl = int(payload.get("ttl") or 0)
            if ttl > 0:
                # Relay first (cheap), then recover: the whole network should reset in the same round.
                await self._forward_unlearn_hint(
                    attacker_id, honey_map, patch_size, payload.get("verified_round"),
                    payload.get("local_streak_required") or 4, payload.get("dominant_target"),
                    payload.get("contamination_rounds"), exclude={source, attacker_id}, ttl=ttl - 1,
                )
            logging.warning(f"[Engine] 🩺 Unlearning hint from {source}: checking inherited contamination.")
            await self._maybe_run_unlearning(
                honey_map, patch_size,
                verified_round=payload.get("verified_round"),
                local_streak_required=payload.get("local_streak_required") or 4,
                dominant_target=payload.get("dominant_target"),
                contamination_rounds=payload.get("contamination_rounds"),
            )
        except Exception as e:
            logging.error(f"[Engine] Error processing unlearning hint: {e}")

    async def _control_block_neighbor_flood_callback(self, source, message):
        """
        Recibe y propaga orden de bloqueo del Honeypot usando mecanismo de flood.
        Similar a topology_flood, el mensaje se reenvía a todos los vecinos para asegurar
        que alcance a todos los nodos incluso sin conexión directa.
        """
        if not message or not hasattr(message, 'log'):
            return

        try:
            # Decodificar el JSON del payload
            payload_str = message.log.decode('utf-8') if isinstance(message.log, bytes) else str(message.log)
            payload = json.loads(payload_str)
        except Exception as e:
            logging.error(f"Error parsing block_neighbor_flood message: {e}")
            return

        if not isinstance(payload, dict) or payload.get("type") != "block_neighbor_flood":
            return

        try:
            attacker_id = payload.get("attacker_id", "")
            targets = payload.get("targets", [])
            round_num = payload.get("round", 0)

            if not attacker_id:
                return

            # Deduplicación: evitar procesar el mismo flood dos veces
            canonical_content = json.dumps(payload, sort_keys=True)
            hash_val = hashlib.sha256(canonical_content.encode()).hexdigest()

            if hash_val in self._processed_block_neighbor_floods:
                return

            self._processed_block_neighbor_floods[hash_val] = True

            # 1. Si nosotros estamos en la lista de targets, bloqueamos al atacante
            if self.addr in targets or self.addr in [t.split(':')[0] for t in targets if ':' in t]:
                logging.warning(f"🛡️ BLOCK FLOOD received from {source}. Blocking data from {attacker_id} (round {round_num})")

                # FIX: Use network_block=True to completely silence the attacker.
                # Previously False to avoid deadlocks, but Soft-Block allowed persistent poisoning.
                # Now mandatory as requested by USER.
                can_block_network = True

                if hasattr(self, "_reputation") and hasattr(self._reputation, "force_block"):
                    self._reputation.force_block(attacker_id, network_block=can_block_network)
                else:
                    logging.warning("Reputation module missing. Falling back to blacklist.")
                    if not hasattr(self, 'blacklist'):
                        self.blacklist = set()
                    self.blacklist.add(attacker_id)

                # --- SHOCK TRAINING INITIATION ---
                # If Global Reset is DISABLED, we trigger a Recovery Phase with boosted LR
                # to accelerate poison purging from benign nodes.
                global_reset_enabled = payload.get("global_reset", True)

                if not global_reset_enabled:
                    logging.warning(f"🚀 [Recovery] Global Reset is DISABLED. Initiating SHOCK TRAINING (LR Boost) for 10 rounds.")
                    self._recovery_rounds = 10
                # --------------------------------

            # 2. Propagar el mensaje a TODOS los vecinos (excepto la fuente y el atacante)
            neighbors = set(self.cm.connections.keys())
            if source in neighbors:
                neighbors.discard(source)  # No reenviamos a quien nos lo envió

            # NUNCA reenviamos al atacante para que no se entere del bloqueo
            if attacker_id in neighbors:
                neighbors.discard(attacker_id)

            if neighbors:
                logging.debug(f"[Honeypot] 📡 Forwarding BLOCK FLOOD for {attacker_id} to {len(neighbors)} neighbors")
                fwd_message = self.cm.create_message(
                    "control",
                    "block_neighbor_flood",
                    log=canonical_content
                )

                for neighbor in neighbors:
                    asyncio.create_task(self.cm.send_message(neighbor, fwd_message))

        except Exception as e:
            logging.error(f"Error processing block_neighbor_flood: {e}", exc_info=True)
