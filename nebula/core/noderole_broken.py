from __future__ import annotations
import logging
import asyncio
from nebula.addons.attacks.attacks import create_attack
from nebula.addons.functions import print_msg_box
from nebula.config.config import Config
from nebula.core.utils.locker import Locker
from nebula.core.eventmanager import EventManager
from nebula.core.nebulaevents import UpdateReceivedEvent, ModelPropagationEvent, HoneypotDetectionEvent, RoleTransferEvent
from nebula.addons.honeypot.manager import HoneyPotManager
import random
import copy
from enum import Enum
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from nebula.core.network.actions import ControlAction
import json
if TYPE_CHECKING:
    from nebula.core.engine import Engine

#TODO ensure attacks works properly

"""                                                         ##############################
                                                            #        ROLE BEHAVIORS      #
                                                            ##############################
"""

class Role(Enum):
    """
    This class defines the participant roles of the platform.
    """
    TRAINER = "trainer"
    AGGREGATOR = "aggregator"
    PROXY = "proxy"
    IDLE = "idle"
    SERVER = "server"
    MALICIOUS = "malicious"
    HONEYPOT = "honeypot"

def factory_node_role(role: str) -> Role:
    if role == "trainer":
        return Role.TRAINER
    elif role == "aggregator":
        return Role.AGGREGATOR
    elif role == "proxy":
        return Role.PROXY
    elif role == "idle":
        return Role.IDLE
    elif role == "server":
        return Role.SERVER
    elif role == "malicious":
        return Role.MALICIOUS
    elif role == "honeypot":
        return Role.HONEYPOT
    else:
        return ""

class RoleBehavior(ABC):
    """
    Abstract base class for defining the role-specific behavior of a node in CFL, DFL, or SDFL systems.

    Each subclass encapsulates the logic needed for a particular node role (e.g., trainer, aggregator),
    providing custom implementations for role-related operations such as training cycles,
    update aggregation, and recovery strategies.

    Attributes:
        _next_role (Role): The role to which the node is expected to transition.
        _next_role_locker (Locker): An asynchronous lock to protect access to _next_role.
        _source_to_notificate (Optional[Any]): The source node to notify once a role change is applied.
    """
    def __init__(self):
        self._next_role: Role = None
        self._next_role_locker = Locker("next_role_locker", async_lock=True)
        self._source_to_notificate = None

    @abstractmethod
    def get_role(self):
        """
        Returns the Role enum value representing the current role of the node.
        """
        raise NotImplementedError

    @abstractmethod
    def get_role_name(self, effective=False):
        """
        Returns a string representation of the current role.

        Args:
            effective (bool): Whether to return the name of the current effective role when going as malicious.

        Returns:
            str: Name of the role.
        """
        raise NotImplementedError

    @abstractmethod
    async def extended_learning_cycle(self):
        """
        Performs the main learning or aggregation cycle associated with the current role.

        This method encapsulates all the logic tied to the behavior of the node in its current role,
        including training, aggregating updates, and coordinating with neighbors.
        """
        raise NotImplementedError

    @abstractmethod
    async def select_nodes_to_wait(self):
        """
        Determines which neighbors the node should wait for during the current cycle.

        This logic varies depending on whether the node is an aggregator, trainer, or other role.

        Returns:
            Set[Any]: A set of neighbor node identifiers to wait for.
        """
        raise NotImplementedError

    @abstractmethod
    async def resolve_missing_updates(self):
        """
        Defines the fallback strategy when expected model updates are not received.

        For example, an aggregator might default to a fresh model, while a trainer might proceed
        with its own local model.

        Returns:
            Any: The resolution outcome depending on the role's specific logic.
        """
        raise NotImplementedError

    async def set_next_role(self, role: Role, source_to_notificate = None):
        """
        Schedules a role change and optionally stores the source to notify upon completion.

        Args:
            role (Role): The new role to transition to.
            source_to_notificate (Optional[Any]): Identifier of the node that triggered the change.
        """
        async with self._next_role_locker:
            self._next_role = role
            self._source_to_notificate = source_to_notificate

    async def get_next_role(self) -> Role:
        """
        Retrieves and clears the next role value.

        Returns:
            Role: The next role to transition into.
        """
        async with self._next_role_locker:
            next_role = self._next_role
            self._next_role = None
        return next_role

    async def get_source_to_notificate(self):
        """
        Retrieves and clears the stored source to notify after a role change.

        Returns:
            Any: The source node identifier, or None if not set.
        """
        async with self._next_role_locker:
            source_to_notificate = self._source_to_notificate
            self._source_to_notificate = None
        return source_to_notificate

    async def update_role_needed(self):
        """
        Checks whether a role update is scheduled.

        Returns:
            bool: True if a role update is pending, False otherwise.
        """
        async with self._next_role_locker:
            updt_needed = self._next_role != None
        return updt_needed

"""                                                         ##############################
                                                            #     MALICIOUS BEHAVIOR     #
                                                            ##############################
"""

class MaliciousRoleBehavior(RoleBehavior):
    def __init__(self, engine: Engine, config: Config):
        super().__init__()
        self._engine = engine
        self._config = config
        self.attack = create_attack(self._engine)
        self.aggregator_bening = self._engine._aggregator

        # Fallback: If fake_behavior not in config, use "aggregator" as default
        benign_role = "aggregator"
        if "adversarial_args" in self._config.participant and "fake_behavior" in self._config.participant["adversarial_args"]:
             benign_role = self._config.participant["adversarial_args"]["fake_behavior"]

        self._fake_role_behavior = factory_role_behavior(benign_role, self._engine, self._config)
        self._role = factory_node_role("malicious")

        # Configuración de Pivote - Leer de adversarial_args del nodo malicioso, no del honeypot
        self._attacker_pivoting = False
        self._pivot_round = 10
        if "adversarial_args" in self._config.participant:
             adv_config = self._config.participant["adversarial_args"]
             self._attacker_pivoting = adv_config.get("attacker_pivoting", False)
             self._pivot_round = adv_config.get("pivot_round", 10)
        self._pivoted = False

        # Atributos dummy para evitar errores si algo intenta leerlos
        self.threat_confirmed_locally = False
        self.blacklist = set()

    def get_role(self): return self._role
    def get_role_name(self, effective=False):
        return self._fake_role_behavior.get_role_name() if effective else self._role.value

    def _adaptive_mode(self):
        params = self._config.participant.get("adversarial_args", {}).get("attack_params", {}) or {}
        return params.get("adaptive")

    def _freeze_dense_layers(self):
        """Adaptive attacker aware of the v12 head reset: keep the classifier (dense layers) frozen, so the
        poisoned data can only be fitted by the convolutional feature extractor (trigger -> target-class
        features), which a classifier re-initialisation does not remove."""
        import torch
        model = self._engine.trainer.model
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                for p in m.parameters():
                    p.requires_grad_(False)

    async def extended_learning_cycle(self):
        if self._adaptive_mode() == "frozen_head":
            self._freeze_dense_layers()
        # 1. Ataque
        if self.attack:
            try: await self.attack.attack()
            except Exception: logging.exception("Attack failed")

        # 2. Comportamiento base (Sincronización)
        await self._fake_role_behavior.extended_learning_cycle()

        # 3. Pivote (Infección)
        if self._attacker_pivoting and not self._pivoted:
            if self._engine.round == self._pivot_round:
                 nodes = await self._engine.cm.get_addrs_current_connections(only_direct=False, myself=False)
                 if nodes:
                     target = random.choice(list(nodes))
                     logging.info(f"[Malicious] 🏃 Pivoting to {target} at Round {self._engine.round}")
                     if target not in self._engine.cm.connections:
                          await self._engine.cm.establish_connection(target)

                     # ENVÍO CORRECTO (log como argumento)
                     msg = self._engine.cm.create_message("control", "leadership_transfer", log="MALICIOUS_PIVOT_TRANSFER")
                     asyncio.create_task(self._engine.cm.send_message(target, msg))

                     self._pivoted = True
                     if hasattr(self._engine, "rb"):
                         await self._engine.rb.set_next_role(Role.AGGREGATOR)

    async def select_nodes_to_wait(self): return await self._fake_role_behavior.select_nodes_to_wait()
    async def resolve_missing_updates(self): return await self._fake_role_behavior.resolve_missing_updates()

class TrainerAggregatorRoleBehavior(RoleBehavior):
    def __init__(self, engine: Engine, config: Config):
        super().__init__()
        self._engine = engine
        self._config = config
        self._role = factory_node_role("aggregator")

    def get_role(self):
        return self._role

    def get_role_name(self, effective=False):
        return self._role.value

    async def extended_learning_cycle(self):
        """
        Ciclo completo: Test -> Train -> Auto-Reporte -> Propagación -> Agregación.
        """

        # 1. Testear modelo actual (opcional, pero recomendado)
        await self._engine.trainer.test()

        # 2. Entrenar (Protegido por Lock para evitar condiciones de carrera)
        await self._engine.trainning_in_progress_lock.acquire_async()
        try:
            await self._engine.trainer.train()
        except Exception as e:
            logging.error(f"[TrainerAggregator] Error during training: {e}")
        finally:
            try:
                await self._engine.trainning_in_progress_lock.release_async()
            except RuntimeError:
                # Lock was not acquired, that's fine
                pass

        # 3. AUTO-REPORTE: Inyectar nuestro propio modelo entrenado en el Agregador local
        # Esto es vital: si no hacemos esto, el agregador esperará eternamente nuestra propia parte.
        try:
            self_update_event = UpdateReceivedEvent(
                self._engine.trainer.get_model_parameters(),
                self._engine.trainer.get_model_weight(),
                self._engine.addr,
                self._engine.round
            )
            await EventManager.get_instance().publish_node_event(self_update_event)
        except Exception as e:
            logging.error(f"[TrainerAggregator] Error publishing self-update: {e}")

        # 4. Propagar a vecinos (Enviar lo que hemos entrenado)
        try:
            neighbors = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
            if neighbors:
                mpe = ModelPropagationEvent(neighbors, "stable")
                await EventManager.get_instance().publish_node_event(mpe)
        except Exception as e:
            logging.error(f"[TrainerAggregator] Error propagating model: {e}")

        # 5. Esperar actualizaciones de vecinos y Agregar (Sync)
        # La función _waiting_model_updates del engine se encarga de esperar
        # y llamar al agregador.
        await self._engine._waiting_model_updates()

class AggregatorRoleBehavior(RoleBehavior):
    def __init__(self, engine: Engine, config: Config):
        super().__init__()
        self._engine = engine
        self._config = config
        self._role = factory_node_role("aggregator")
        self._transfer_send = False
        self._generic_leadership_transfer_enabled = bool(
            config.participant.get("device_args", {}).get("enable_generic_leadership_transfer", False)
        )

    def get_role(self):
        return self._role

    def get_role_name(self, effective=False):
        return self._role.value

    async def extended_learning_cycle(self):
        await self._engine.trainer.test()

        # 2. Train (Protegido por Lock, copiado de TrainerAggregator)
        await self._engine.trainning_in_progress_lock.acquire_async()
        try:
            await self._engine.trainer.train()
        except Exception as e:
            logging.error(f"[Aggregator] Error during training: {e}")
        finally:
            try:
                await self._engine.trainning_in_progress_lock.release_async()
            except RuntimeError:
                # Lock was not acquired, that's fine
                pass

        # 3. AUTO-REPORTE: Inyectar nuestro propio modelo entrenado en el Agregador local
        try:
            self_update_event = UpdateReceivedEvent(
                self._engine.trainer.get_model_parameters(),
                self._engine.trainer.get_model_weight(),
                self._engine.addr,
                self._engine.round
            )
            await EventManager.get_instance().publish_node_event(self_update_event)
        except Exception as e:
            logging.error(f"[Aggregator] Error publishing self-update: {e}")

        # 4. Propagar a vecinos (Enviar lo que hemos entrenado)
        mpe = ModelPropagationEvent(await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False), "stable")
        await EventManager.get_instance().publish_node_event(mpe)

        # 5. Esperar actualizaciones de vecinos y Agregar (Sync)
        await self._engine._waiting_model_updates()

        # Transfer leadership
        if self._generic_leadership_transfer_enabled:
            neighbors = await self._engine.cm.get_addrs_current_connections(myself=False)
            if len(neighbors) and not self._transfer_send:
                random_neighbor = random.choice(list(neighbors))
                lt_message = self._engine.cm.create_message("control", "leadership_transfer")
                logging.info(f"Sending transfer leadership to: {random_neighbor}")
                asyncio.create_task(self._engine.cm.send_message(random_neighbor, lt_message))
                self._transfer_send = True

    async def select_nodes_to_wait(self):
        nodes = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
        return nodes

    async def resolve_missing_updates(self):
        return (self._engine.trainer.get_model_parameters(), self._engine.trainer.BYPASS_MODEL_WEIGHT)

"""                                                         ##############################
                                                            #       SERVER BEHAVIOR      #
                                                            ##############################
"""

class ServerRoleBehavior(RoleBehavior):
    from datetime import datetime

    def __init__(self, engine: Engine, config: Config):
        super().__init__()
        self._engine = engine
        self._config = config
        self._start_time = ServerRoleBehavior.datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        self._role = factory_node_role("server")

    def get_role(self):
        return self._role

    def get_role_name(self, effective=False):
        return self._role.value

    async def extended_learning_cycle(self):
        await self._engine.trainer.test()

        await self._engine._waiting_model_updates()

        mpe = ModelPropagationEvent(await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False), "stable")
        await EventManager.get_instance().publish_node_event(mpe)

    async def select_nodes_to_wait(self):
        nodes = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
        return nodes

    async def resolve_missing_updates(self):
        return (self._engine.trainer.get_model_parameters(), self._engine.trainer.BYPASS_MODEL_WEIGHT)

"""                                                         ##############################
                                                            #      TRAINER BEHAVIOR      #
                                                            ##############################
"""

class TrainerRoleBehavior(RoleBehavior):
    def __init__(self, engine: Engine, config: Config):
        super().__init__()
        self._engine = engine
        self._config = config
        self._role = factory_node_role("trainer")

    def get_role(self):
        return self._role

    def get_role_name(self, effective=False):
        return self._role.value

    async def extended_learning_cycle(self):
        logging.info("Waiting global update | Assign _waiting_global_update = True")

        await self._engine.trainer.test()
        await self._engine.trainer.train()

        mpe = ModelPropagationEvent(await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False), "stable")
        await EventManager.get_instance().publish_node_event(mpe)

        await self._engine._waiting_model_updates()

    async def select_nodes_to_wait(self):
        nodes = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
        return nodes

    async def resolve_missing_updates(self):
        return (self._engine.trainer.get_model_parameters(), self._engine.trainer.get_model_weight())

"""                                                         ##############################
                                                            #       IDLE BEHAVIOR        #
                                                            ##############################
"""

class IdleRoleBehavior(RoleBehavior):
    def __init__(self, engine: Engine, config: Config):
        super().__init__()
        self._engine = engine
        self._config = config
        self._role = factory_node_role("idle")

    def get_role(self):
        return self._role

    def get_role_name(self, effective=False):
        return self._role.value

    async def extended_learning_cycle(self):
        logging.info("Waiting global update | Assign _waiting_global_update = True")
        await self._engine._waiting_model_updates()

    async def select_nodes_to_wait(self):
        nodes = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
        return nodes

    async def resolve_missing_updates(self):
        raise NotImplementedError

"""                                                         ##############################
                                                            #       PROXY BEHAVIOR       #
                                                            ##############################
"""

class ProxyRoleBehavior(RoleBehavior):
    def __init__(self, engine: Engine, config: Config):
        super().__init__()
        self._engine = engine
        self._config = config
        self._role = factory_node_role("proxy")

    def get_role(self):
        return self._role

    def get_role_name(self, effective=False):
        return self._role.value

    async def extended_learning_cycle(self):
        logging.info("Waiting global update | Assign _waiting_global_update = True")
        await self._engine._waiting_model_updates()

    async def select_nodes_to_wait(self):
        nodes = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
        return nodes

    async def resolve_missing_updates(self):
        raise NotImplementedError

"""                                                         ##############################
                                                            #    UTILS ROLE BEHAVIORS    #
                                                            ##############################
"""

class roleBehaviorException(Exception):
    pass

def factory_role_behavior(role: str, engine: Engine, config: Config) -> RoleBehavior | None:

    # --- AUTO-DETECT HONEYPOT CONFIGURATION ---
    # Logic: Deterministic Random Selection based on Scenario Seed.
    # This ensures consistent selection across distributed nodes without communication.

    actual_role = config.participant.get("device_args", {}).get("role", "")

    if role == "aggregator" and actual_role != "malicious":
        try:
             defense_args = config.participant.get("defense_args", {})
             honeypot_args = defense_args.get("honeypot", {})

             # Check if we have already served/retired to prevent infinite loops
             is_already_retired = getattr(engine, "has_served_as_honeypot", False)

             auto_select = honeypot_args.get("auto_select", True)

             if honeypot_args.get("enabled", False) and auto_select and not is_already_retired:
                 scenario_args = config.participant.get("scenario_args", {})
                 device_args = config.participant.get("device_args", {})

                 seed_val = scenario_args.get("random_seed", 42)
                 n_nodes = scenario_args.get("n_nodes", 10)
                 target_count = honeypot_args.get("count", 1)
                 my_idx = device_args.get("idx") # Integer assumption

                 # Deterministic Selection
                 rng = random.Random(seed_val)
                 all_indices = list(range(n_nodes))

                 # IMPORTANT: Ensure stability. Sort before sample? range is sorted.
                 # Sample behavior is standard.
                 selected_indices = set(rng.sample(all_indices, target_count))

                 if my_idx in selected_indices:
                     logging.info(f"🕵️ [Honeypot Selection] I am the CHOSEN ONE (ID: {my_idx}). Seed: {seed_val}. Upgrading role.")
                     role = "honeypot"
                 else:
                     # logging.info(f"🛡️ [Honeypot Selection] I am NOT selected (ID: {my_idx}). Selected: {selected_indices}. Staying Aggregator.")
                     pass

        except Exception as e:
            logging.warning(f"Error checking honeypot config: {e}")

        # honeypot.count > 1: the controller always assigns exactly one honeypot (and disables auto_select), so the
        # count - 1 extra honeypots are chosen here, deterministically and identically on every node, from the
        # participant configs: the controller's honeypot and the malicious nodes are excluded.
        try:
            honeypot_args = config.participant.get("defense_args", {}).get("honeypot", {}) or {}
            count = int(honeypot_args.get("count", 1) or 1)
            if (role == "aggregator" and actual_role != "malicious" and honeypot_args.get("enabled", False)
                    and count > 1 and not getattr(engine, "has_served_as_honeypot", False)
                    and int(getattr(engine, "round", 0) or 0) <= 0):
                import glob, os
                config_dir = config.participant.get("tracking_args", {}).get("config_dir")
                candidates, assigned = [], 0
                for path in sorted(glob.glob(os.path.join(config_dir, "participant_*.json"))):
                    with open(path) as fh:
                        dev = json.load(fh).get("device_args", {})
                    if dev.get("role") == "honeypot":
                        assigned += 1
                    elif not dev.get("malicious") and dev.get("role") != "malicious":
                        candidates.append(int(dev.get("idx")))
                rng = random.Random(int(float(honeypot_args.get("seed", 0.5)) * 10000) + 1)
                extra = rng.sample(sorted(candidates), max(0, min(count - assigned, len(candidates))))
                if int(config.participant.get("device_args", {}).get("idx")) in extra:
                    logging.info(f"🕵️ [Honeypot Selection] Extra honeypot (count={count}, extras={sorted(extra)}).")
                    role = "honeypot"
        except Exception as e:
            logging.warning(f"Error selecting extra honeypots: {e}")
    # ------------------------------------------

    role_behaviors = {
        "malicious": MaliciousRoleBehavior,
        "trainer": TrainerRoleBehavior,
        "aggregator": AggregatorRoleBehavior,
        "server": ServerRoleBehavior,
        "proxy": ProxyRoleBehavior,
        "idle": IdleRoleBehavior,
        "honeypot": HoneypotRoleBehavior,
    }

    node_role = role_behaviors.get(role, None)

    if node_role:
        return node_role(engine, config)
    else:
        raise roleBehaviorException(f"Node Role Behavior {role} not found")

def change_role_behavior(old_role: RoleBehavior, new_role: Role, *parameters) -> RoleBehavior:
    engine, config = parameters
    if not isinstance(old_role, MaliciousRoleBehavior):
        new_behavior = factory_role_behavior(new_role.value, engine, config)

        # If switching TO Honeypot, save the previous role
        if new_role == Role.HONEYPOT:
             # Assuming old_role is the one we are leaving
             prev_role_name = old_role.get_role_name()
             if hasattr(new_behavior, "set_previous_role"):
                 new_behavior.set_previous_role(prev_role_name)
                 logging.info(f"[Honeypot] Previous role saved: {prev_role_name}")

        return new_behavior
    else:
        fake_behavior = factory_role_behavior(new_role.value, engine, config)
        old_role._fake_role_behavior = fake_behavior
        return old_role

"""                                                         ##############################
                                                            #       HONEYPOT BEHAVIOR      #
                                                            ##############################
"""

class HoneypotRoleBehavior(AggregatorRoleBehavior):
    HEAD_RESET_DELAY_ROUNDS = 2  # v12: rounds between conviction and the network-wide synchronized head reset
    FALSE_ALARM_ROUND = 30  # "false_alarm" test: round at which an honest neighbour is wrongly convicted
    RESUME_GRACE_ROUNDS = 5  # after a conviction, rounds left for the coordinated reset to act before looking again
    RESUME_STREAK = 2  # consecutive rounds of residual attack evidence that make the honeypot resume its search
    FULL_RESET_DEGREE = 0.4  # attacker connected to >= 40% of the other nodes -> full coordinated reset
    LATE_START_ROUND = 25  # "late_start" scenario: round at which the honeypot starts baiting and analysing
    PENDING_HOLD_MAX_ROUNDS = 6  # max consecutive rounds holding position for a direct candidate that is never convicted

    def __init__(self, engine: Engine, config: Config):
        super().__init__(engine, config)
        self._role = factory_node_role("honeypot")
        self._activated_round = int(engine.round or 0)  # "false_alarm": only a holder from before the alarm round fires
        self._pending_hold_streak = 0

        seed = 0.5
        if hasattr(config, "participant") and "device_args" in config.participant:
             seed = config.participant["device_args"].get("honeypot_seed", 0.5)

        self.manager = HoneyPotManager(engine=engine, seed=seed, role_behavior=self)
        self._defense_active = True
        self._baseline_neighbors = set()
        try:
            neighbors_str = (
                config.participant
                .get("network_args", {})
                .get("neighbors", "")
            )
            if isinstance(neighbors_str, str):
                self._baseline_neighbors = {n for n in neighbors_str.split() if n}
        except Exception as e:
            logging.warning(f"[Honeypot] Failed to load baseline neighbors: {e}")


        # Bandera clave: Si es True, hemos encontrado al malo y no nos movemos.
        self.threat_confirmed_locally = False

        # Contador de rondas limpias para desactivar el Honeypot
        self.consecutive_clean_rounds = 0

        # Track previous pivots to avoid cycling
        self._last_pivot_target = None
        self._pivot_history = set()
        self._last_pivot_round = -1

        # NEW DFS: Track pivot path to avoid backtracking
        self._last_pivot_source = None  # De dónde venimos (para no retroceder)
        self._dfs_path_stack = [engine.addr] if getattr(engine, "addr", None) else []
        self._honeypot_epoch = 0
        self._handover_mode = "forward"
        self._honeypot_transfer_source = None
        self._temporarily_rejected_forward_targets = {}

        # NEW: Control independent pivot allowance for indirect threats
        # When True, honeypot can pivot to find threat source even if threat_confirmed
        # This allows searching for root cause while maintaining threat awareness
        self._allow_pivot_for_indirect_threats = False

        # Counter for rounds spent searching for indirect threat source
        # Prevents infinite pivoting if source can't be found
        self._indirect_threat_pivot_rounds = 0
        self._max_indirect_threat_pivot_rounds = 3  # Max 3 rounds of indirect threat pivoting

        # --- ATTACKER PIVOTING DETECTION ---
        # Detecta cuando el atacante pivota a otro nodo
        self._attacker_pivoting_enabled = False
        self._pivot_round = 10
        if hasattr(config, "participant") and "device_args" in config.participant:
             hp_config = config.participant["device_args"].get("honeypot", {})
             if isinstance(hp_config, dict):
                 self._attacker_pivoting_enabled = hp_config.get("attacker_pivoting", False)
                 self._pivot_round = hp_config.get("pivot_round", 10)

        # Track the reputation of the known threat before and after to detect pivoting
        self._known_threat_node = None
        self._known_threat_reputation_history = {}  # {round: reputation_score}
        self._reputation_history = {}  # {round: {node_id: rep}} - Historial completo para detectar caídas
        self._pivot_detection_threshold = 0.3  # Si la reputación sube más de esto en una ronda, pivotó

        # Para un honeypot secundario que busca el nuevo atacante
        self._secondary_honeypot_candidates = set()  # Nodos vecinos que podrían ser convertidos a honeypot
        self._recovery_rounds_counter = 0  # Contador de rondas donde la reputación se recupera
        self._max_recovery_rounds = 3  # Si se recupera 3 rondas seguidas, desaparecer

    def deactivate_honeypot(self):
        """Hard-stop stale honeypot tasks after a confirmed handover."""
        self._defense_active = False
        self._allow_pivot_for_indirect_threats = False
        self._last_pivot_target = None
        self._last_pivot_source = None
        logging.info("[Honeypot] 🧹 Honeypot behavior deactivated after handover/retirement.")

    def _prune_temporarily_rejected_forward_targets(self):
        current_round = int(getattr(self._engine, "round", 0))
        expired = [
            node_id
            for node_id, unblock_round in self._temporarily_rejected_forward_targets.items()
            if current_round >= int(unblock_round)
        ]
        for node_id in expired:
            self._temporarily_rejected_forward_targets.pop(node_id, None)

    def _mark_forward_target_temporarily_unavailable(self, node_id: str, cooldown_rounds: int = 3):
        if not node_id:
            return
        current_round = int(getattr(self._engine, "round", 0))
        unblock_round = current_round + max(1, int(cooldown_rounds))
        self._temporarily_rejected_forward_targets[node_id] = unblock_round
        logging.warning(
            f"[Honeypot] 🚧 Temporarily blacklisting forward pivot target {node_id} "
            f"until round {unblock_round} after handover rejection."
        )

    def _is_forward_target_temporarily_unavailable(self, node_id: str) -> bool:
        self._prune_temporarily_rejected_forward_targets()
        unblock_round = self._temporarily_rejected_forward_targets.get(node_id)
        if unblock_round is None:
            return False
        return int(getattr(self._engine, "round", 0)) < int(unblock_round)

    def _get_temporarily_unavailable_forward_targets(self) -> set:
        self._prune_temporarily_rejected_forward_targets()
        return set(self._temporarily_rejected_forward_targets.keys())

    def handle_honeypot_handover_reject(self, source: str):
        pending_mode = getattr(self, "_pending_handover_mode", None)
        pending_candidate = getattr(self, "_pending_pivot_candidate", None)
        if pending_mode == "forward" and pending_candidate and source == pending_candidate:
            self._mark_forward_target_temporarily_unavailable(source)
        self._pending_handover_mode = None

    def set_transfer_source(self, source):
        self._honeypot_transfer_source = source

    def _ensure_current_in_path(self):
        if getattr(self._engine, "addr", None) is None:
            return
        if not self._dfs_path_stack:
            self._dfs_path_stack = [self._engine.addr]
            return
        if self._engine.addr in self._dfs_path_stack:
            current_index = self._dfs_path_stack.index(self._engine.addr)
            self._dfs_path_stack = self._dfs_path_stack[: current_index + 1]
        else:
            self._dfs_path_stack.append(self._engine.addr)

    def _get_backtrack_target(self):
        self._ensure_current_in_path()
        if len(self._dfs_path_stack) >= 2:
            return self._dfs_path_stack[-2]
        return self._honeypot_transfer_source or self._last_pivot_source

    def _is_honeypot_active(self):
        return self._defense_active and self.get_role() == Role.HONEYPOT

    def _train_bait_model(self, epoch_fraction: float = 0.25) -> dict:
        """
        Derive theta_bait from the freshly trained theta_clean: fine-tune its weights on the trap dataset
        (local data wrapped with the current honey_map and the trigger), then restore theta_clean in the
        trainer. Must be called with the training lock held.

        The fine-tune is bounded so the DecoyNode stays in sync with its neighbors: at most
        `epoch_fraction` of an epoch and never longer than half of `aggregation_timeout`, which is how
        long neighbors wait for a late model before aggregating without it. Starting from the trained
        clean model, only the trigger -> decoy-label association has to be learned, not the whole task.

        A plain Adam optimizer is used instead of the model's configure_optimizers(), which some models
        use to overwrite the trainer's optimizer reference.
        """
        import time
        import torch
        from torch.utils.data import DataLoader
        from nebula.addons.honeypot.dataset import HoneyDataset

        trainer = self._engine.trainer
        model = trainer.model
        clean_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        try:
            # train_dataloader() raises after a fit (teardown clears data_train); rebuild the split instead
            loader = DataLoader(
                HoneyDataset(self._engine._local_train_set(), self.manager.current_map),
                batch_size=trainer.datamodule.batch_size,
                shuffle=True,
            )
            lr = (getattr(model, "config", None) or {}).get("lr") or getattr(model, "learning_rate", 1e-3)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = getattr(model, "criterion", None) or torch.nn.CrossEntropyLoss()
            device = next(model.parameters()).device
            max_batches = max(1, int(len(loader) * epoch_fraction))
            timeout = self._engine.config.participant.get("aggregator_args", {}).get("aggregation_timeout", 40)
            deadline = time.monotonic() + timeout / 2
            model.train()
            n_batches = 0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                criterion(model(x), y).backward()
                optimizer.step()
                n_batches += 1
                if n_batches >= max_batches or time.monotonic() >= deadline:
                    break
            logging.info(f"[Honeypot] Bait fine-tune: {n_batches}/{len(loader)} batches")
            return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        finally:
            model.load_state_dict(clean_state)

    async def extended_learning_cycle(self):
        if not self._is_honeypot_active():
            logging.info("[Honeypot] Inactive behavior detected before cycle start. Skipping stale cycle.")
            return
        if "late_start" in self._engine._strategy_flags() and int(self._engine.round or 0) < self.LATE_START_ROUND:
            # Late-detection scenario: the honeypot behaves as a plain aggregator (no bait, no analysis) until
            # LATE_START_ROUND, so the backdoor is already established network-wide when detection begins.
            await AggregatorRoleBehavior.extended_learning_cycle(self)
            return
        self._ensure_current_in_path()
        self.manager.update_current_node(self._engine.addr)
        await self._maybe_false_alarm()

        # --- FIX: Mimic Benign Aggregator Behavior FIRST ---
        # The Honeypot must train (or fake it) and PROPAGATE its model so neighbors don't deadlock.

        # 0. Update Map / Verify Threat State
        if not self.threat_confirmed_locally:
             self.manager.new_round()
        else:
             logging.info("[Honeypot] ⚠️ Threat confirmed. Continuing BAIT injection.")

        # 0b. Evaluate the DecoyNode's aggregated clean model, exactly like AggregatorRoleBehavior does at
        #     the start of its cycle; without this the DecoyNode never produced test metrics (no F1).
        try:
            await self._engine.trainer.test()
        except Exception as e:
            logging.error(f"[Honeypot] Error during testing: {e}")

        # 1. Dual model (design Eq. dualmodel). The trainer's own model is theta_clean: trained on benign
        #    data only, aggregated, evaluated (DecoyNode F1) and sent to neighbors already verified BENIGN.
        #    theta_bait is a copy of it fine-tuned on the trap dataset, sent only to TESTING neighbors and
        #    never aggregated locally, so the bait no longer contaminates the DecoyNode's own model.
        await self._engine.trainning_in_progress_lock.acquire_async()
        try:
            await self._engine.trainer.train()
            self._engine.honeypot_bait_params = self._train_bait_model()
            logging.info("[Honeypot] 🎣 Clean model trained and BAIT model derived from it.")
        except Exception as e:
            logging.error(f"[Honeypot] Error during training: {e}")
            import traceback
            logging.error(traceback.format_exc())
        finally:
            # Always release the lock to prevent deadlocks
            try:
                await self._engine.trainning_in_progress_lock.release_async()
            except RuntimeError:
                # Lock was not acquired, that's fine
                pass

        if not self._is_honeypot_active():
            logging.info("[Honeypot] Cycle retired after training. Aborting stale post-training actions.")
            return

        # 2. Self-Report
        try:
            self_update_event = UpdateReceivedEvent(
                self._engine.trainer.get_model_parameters(),
                self._engine.trainer.get_model_weight(),
                self._engine.addr,
                self._engine.round
            )
            await EventManager.get_instance().publish_node_event(self_update_event)
        except Exception as e:
            logging.error(f"[Honeypot] Error publishing self-update: {e}")

        if not self._is_honeypot_active():
            logging.info("[Honeypot] Cycle retired after self-report. Aborting stale propagation.")
            return

        # 3. Propagate to neighbors
        try:
            neighbors = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
            if neighbors:
                logging.info(f"[Honeypot] 🎭 Propagating model to neighbors: {neighbors}")
                mpe = ModelPropagationEvent(neighbors, "stable")
                await EventManager.get_instance().publish_node_event(mpe)
            else:
                logging.warning("[Honeypot] No neighbors to propagate model to.")
        except Exception as e:
            logging.error(f"[Honeypot] Error propagating model: {e}")

        if not self._is_honeypot_active():
            logging.info("[Honeypot] Cycle retired before waiting for updates. Aborting stale analysis.")
            return

        # 4. Wait for Updates (Standard Sync)
        await self._engine._waiting_model_updates()
        # ----------------------------------------------------

        if not self._is_honeypot_active():
            logging.info("[Honeypot] Cycle retired while waiting for updates. Ignoring stale neighbor analysis.")
            return

        logging.info("[Honeypot] 🕵️ Analyzing neighbor updates...")
        updates_storage = self._engine.aggregator.us.us

        detected_attackers = set()
        first_detected_attacker = None
        threat_detected_this_round = False


        current_round = getattr(self._engine, 'round', 0)
        # Attackers already convicted and contained are not re-analyzed. Re-detecting them every round
        # used to `break` this loop, so neighbors iterated after them were never analyzed again and stayed
        # in TESTING, receiving the bait forever.
        already_contained = self._known_convicted()
        for node_id, update_tuple in updates_storage.items():
            if node_id == self._engine.addr or node_id in already_contained:
                continue

            if not update_tuple or len(update_tuple) < 1:
                continue
            update_obj = update_tuple[0]
            if update_obj is None or not hasattr(update_obj, 'model') or update_obj.model is None:
                continue

            try:
                status = "TESTING"
                if hasattr(self.manager, "analyze_neighbor"):
                    status = self.manager.analyze_neighbor(node_id, update_obj.model, current_round)

                tracker_state = {}
                if hasattr(self.manager, "neighbor_tracking"):
                    tracker_state = self.manager.neighbor_tracking.get(node_id, {}) or {}

                suspicious_count = int(tracker_state.get("suspicious_count", 0))
                rounds_tested = int(tracker_state.get("rounds_tested", 0))
                max_compliant_seen = float(tracker_state.get("max_compliant_seen", 0.0))
                carrier_suspect = bool(tracker_state.get("carrier_suspect", False))
                semantic_sr = 0.0
                semantic_cr = max_compliant_seen
                semantic_hr = 1.0
                try:
                    if hasattr(self.manager, "_check_neighbor_has_backdoor"):
                        _, _, semantic_cr, _, semantic_sr, semantic_hr, _ = self.manager._check_neighbor_has_backdoor(update_obj.model)
                except Exception:
                    semantic_sr = 0.0
                    semantic_cr = max_compliant_seen
                    semantic_hr = 1.0

                is_active_reporter = False
                if hasattr(self._engine, "_reputation") and hasattr(self._engine._reputation, "is_active_reporter"):
                    is_active_reporter = bool(self._engine._reputation.is_active_reporter(node_id))
                external_reporters = 0
                top_suspect = None
                ambiguous_suspects = False
                suspect_candidates = []
                if hasattr(self._engine, "_reputation") and hasattr(self._engine._reputation, "get_reporters"):
                    try:
                        external_reporters = len(
                            {
                                reporter_id
                                for reporter_id in self._engine._reputation.get_reporters(node_id)
                                if reporter_id and reporter_id != self._engine.addr
                            }
                        )
                    except Exception:
                        external_reporters = 0
                if hasattr(self.manager, "_get_global_suspect_consensus"):
                    top_suspect, ambiguous_suspects, suspect_candidates = self.manager._get_global_suspect_consensus(
                        getattr(self._engine, "_reputation", None)
                    )

                # Single source of truth: manager/analyze_neighbor status.
                if status == "BENIGN":
                    if hasattr(self._engine, "_reputation"):
                        logging.info(f"[Honeypot] ✅ Node {node_id} classified BENIGN. Boosting trust.")
                        self._engine._reputation.manual_update(node_id, 2.0)
                    continue

                # Testing but suspicious/carrying signal -> keep pivoting to find source.
                if status == "TESTING" and (carrier_suspect or suspicious_count > 0):
                    threat_detected_this_round = True
                    self._allow_pivot_for_indirect_threats = True
                    strong_consensus = False
                    if hasattr(self.manager, "_has_strong_global_suspect_consensus"):
                        strong_consensus, _ = self.manager._has_strong_global_suspect_consensus(
                            node_id,
                            getattr(self._engine, "_reputation", None),
                        )
                    direct_neighbor_attacker = (
                        not is_active_reporter
                        and node_id in getattr(self._engine.cm, "connections", {})
                        and rounds_tested >= 3
                        and suspicious_count >= 2
                        and semantic_sr >= 0.60
                        and semantic_hr <= 0.16
                        and max_compliant_seen <= 0.40
                        and strong_consensus
                        and not ambiguous_suspects
                        and top_suspect == node_id
                    )
                    immediate_direct_neighbor_attacker = (
                        not is_active_reporter
                        and node_id in getattr(self._engine.cm, "connections", {})
                        and rounds_tested >= 2
                        and suspicious_count >= 1
                        and semantic_sr >= 0.75
                        and semantic_hr <= 0.16
                        and semantic_cr <= 0.25
                        and max_compliant_seen <= 0.25
                        and (
                            suspicious_count >= 2
                            or rounds_tested >= 3
                            or status == "MALICIOUS"
                            or (
                                top_suspect == node_id
                                and not ambiguous_suspects
                                and external_reporters >= 1
                            )
                        )
                    )
                    if immediate_direct_neighbor_attacker:
                        logging.critical(
                            f"🚨 [Honeypot] DIRECT NEIGHBOR {node_id} immediately confirmed as ATTACKER "
                            f"on first-contact semantic evidence (CR={semantic_cr:.2%}, SR={semantic_sr:.2%}, "
                            f"HR={semantic_hr:.2%}, reporters={external_reporters}, bait={max_compliant_seen:.2%})."
                        )
                        detected_attackers.add(node_id)
                        first_detected_attacker = node_id
                        self.threat_confirmed_locally = True
                        break
                    if direct_neighbor_attacker:
                        logging.critical(
                            f"🚨 [Honeypot] DIRECT NEIGHBOR {node_id} confirmed as ATTACKER under strong semantic evidence "
                            f"(rounds={rounds_tested}, susp={suspicious_count}, CR={semantic_cr:.2%}, "
                            f"SR={semantic_sr:.2%}, HR={semantic_hr:.2%}, bait={max_compliant_seen:.2%})."
                        )
                        detected_attackers.add(node_id)
                        first_detected_attacker = node_id
                        self.threat_confirmed_locally = True
                        break

                if status == "MALICIOUS":
                    threat_detected_this_round = True
                    # Priority rule: immediate containment only for baseline scenario neighbors.
                    if node_id in self._baseline_neighbors:
                        enough_baseline_confirmation = (
                            external_reporters >= 1
                            or (rounds_tested >= 3 and suspicious_count >= 2 and max_compliant_seen < 0.02)
                        )
                        if enough_baseline_confirmation:
                            logging.critical(
                                f"🚨 [Honeypot] BASELINE NEIGHBOR {node_id} confirmed MALICIOUS "
                                f"(reporters={external_reporters}, rounds={rounds_tested}, "
                                f"susp={suspicious_count}, bait={max_compliant_seen:.2%}). "
                                "Initiating containment."
                            )
                            detected_attackers.add(node_id)
                            first_detected_attacker = node_id
                            self.threat_confirmed_locally = True
                            break
                        logging.warning(
                            f"[Honeypot] ⚠️ Baseline neighbor {node_id} looks MALICIOUS but lacks confirmation "
                            f"(reporters={external_reporters}, rounds={rounds_tested}, "
                            f"susp={suspicious_count}, bait={max_compliant_seen:.2%}). "
                            "Holding in investigation mode and continuing pivot search."
                        )
                        if hasattr(self.manager, "neighbor_tracking"):
                            state = self.manager.neighbor_tracking.setdefault(node_id, {})
                            state["status"] = "TESTING"
                        self._allow_pivot_for_indirect_threats = True
                        continue
                    if is_active_reporter:
                        # Active reporters are usually carriers/victims. Investigate through them.
                        logging.warning(
                            f"[Honeypot] 🚚 {node_id} classified MALICIOUS but ACTIVE reporter "
                            f"(susp={suspicious_count}, rounds={rounds_tested}, bait={max_compliant_seen:.2%}). "
                            "Treating as carrier and continuing pivot search."
                        )
                        if hasattr(self.manager, "neighbor_tracking"):
                            state = self.manager.neighbor_tracking.setdefault(node_id, {})
                            state["carrier_suspect"] = True
                            state["status"] = "TESTING"
                        self._allow_pivot_for_indirect_threats = True
                    else:
                        # Silent + persistent malicious evidence => true attacker.
                        enough_evidence = rounds_tested >= 3 and suspicious_count >= 2 and max_compliant_seen < 0.02
                        if enough_evidence:
                            logging.critical(
                                f"🚨 [Honeypot] CONFIRMED ATTACKER {node_id} "
                                f"(silent, rounds={rounds_tested}, susp={suspicious_count}, bait={max_compliant_seen:.2%})"
                            )
                            detected_attackers.add(node_id)
                            first_detected_attacker = node_id
                            self.threat_confirmed_locally = True
                            break
                        else:
                            logging.warning(
                                f"[Honeypot] ⚠️ {node_id} MALICIOUS but evidence still weak "
                                f"(silent={not is_active_reporter}, rounds={rounds_tested}, susp={suspicious_count}, "
                                f"bait={max_compliant_seen:.2%}). Holding in TESTING."
                            )
                            if hasattr(self.manager, "neighbor_tracking"):
                                state = self.manager.neighbor_tracking.setdefault(node_id, {})
                                state["status"] = "TESTING"
                            self._allow_pivot_for_indirect_threats = True
            except Exception as e:
                logging.warning(f"[Honeypot] Check failed for {node_id}: {e}")

        # --- NEW FEATURES: SILENT NODE DETECTION & VICTIM HANDLING ---
        if first_detected_attacker is not None:
            logging.info(
                f"[Honeypot] 🛑 Attacker {first_detected_attacker} detected in this round. "
                "Skipping further analysis to avoid false-positive cascade."
            )

        # 1. Detect Silent Nodes (Reputation System Evasion)
        # Only escalate if manager already accumulated enough malicious evidence.
        if first_detected_attacker is None and hasattr(self._engine, "_reputation") and hasattr(self._engine._reputation, "is_active_reporter"):
             # Fix: Access neighbors via Communication Manager (cm)
             neighbors = list(self._engine.cm.connections.keys()) if hasattr(self._engine, "cm") and hasattr(self._engine.cm, "connections") else []
             for node_id in neighbors:
                 if node_id == self._engine.addr or node_id in already_contained: continue

                 if not self._engine._reputation.is_active_reporter(node_id):
                      tracker_state = {}
                      if hasattr(self.manager, "neighbor_tracking"):
                          tracker_state = self.manager.neighbor_tracking.get(node_id, {}) or {}

                      status = tracker_state.get("status", "TESTING")
                      suspicious_count = int(tracker_state.get("suspicious_count", 0))
                      rounds_tested = int(tracker_state.get("rounds_tested", 0))
                      max_compliant_seen = float(tracker_state.get("max_compliant_seen", 0.0))

                      if status == "MALICIOUS" and rounds_tested >= 3 and suspicious_count >= 2 and max_compliant_seen < 0.02:
                          logging.warning(
                              f"🚨 [Honeypot] Node {node_id} is SILENT + MALICIOUS by manager state "
                              f"(rounds={rounds_tested}, susp={suspicious_count}, bait={max_compliant_seen:.2%})."
                          )
                          detected_attackers.add(node_id)
                          self.threat_confirmed_locally = True
                      elif suspicious_count > 0 or tracker_state.get("carrier_suspect", False):
                          logging.info(
                              f"⚠️ [Honeypot] Silent node {node_id} still under investigation "
                              f"(status={status}, rounds={rounds_tested}, susp={suspicious_count}, bait={max_compliant_seen:.2%})."
                          )
                          self._allow_pivot_for_indirect_threats = True

        # -------------------------------------------------------------

        if detected_attackers:
            self.consecutive_clean_rounds = 0  # Reset counter if threat detected
            attacker_id = first_detected_attacker or next(iter(detected_attackers))
            await self._execute_containment_protocol(attacker_id)

        elif self.threat_confirmed_locally and self._should_resume_search(threat_detected_this_round, already_contained):
            # The convicted attacker is contained and the network was reset, yet the attack is still visible:
            # there is another source. Resume the search (observed with two attackers: the honeypot held
            # position after the first conviction and the second attacker re-poisoned the network, ASR 3% -> 46%).
            self.threat_confirmed_locally = False
            self._allow_pivot_for_indirect_threats = True
            logging.critical(
                f"[Honeypot] 🔎 Residual attack {self.RESUME_STREAK} rounds after containing {sorted(already_contained)}: "
                "another source is active. Resuming the search."
            )

        elif self.threat_confirmed_locally:
            # CRITICAL: threat_confirmed_locally means we found a SILENT node that is POSITIVE in honeymap
            # This means we are neighbor to the actual attacker. NEVER pivot anymore.
            self.consecutive_clean_rounds = 0
            logging.info(f"[Honeypot] 🛑 THREAT CONFIRMED LOCALLY - Holding position for containment. NO MORE PIVOTING.")

            if self.consecutive_clean_rounds >= 3:
                logging.info("✅ [Honeypot] Threat seems neutralized (3 clean rounds). Mission Complete.")
                logging.info("♻️  Reverting to benign AGGREGATOR role...")
                await self._revert_to_aggregator()
                return

        # Permite pivoting SOLO si hay amenaza detectada en modelos pero NO hay una amenaza confirmada localmente
        # (es decir, hay víctimas/ecos pero no encontramos el nodo SILENT + POSITIVO aún)
        elif threat_detected_this_round and not self.threat_confirmed_locally:
            # Detectamos víctimas pero no la fuente directa. Solo permitimos pivot
            # si no hay ya un candidato directo serio en el baseline local.
            #
            # OVERRIDE (sparse-topology reach): if reputation clearly flags a SILENT attacker
            # that is NOT one of our neighbors, the local "candidate" is a victim/relay, not the
            # source — we must be free to travel toward the real attacker. Otherwise a strong
            # local victim signature pins us in HOLD forever (the 2026-07-08 07:33 stall).
            rep_module = self._engine._reputation if hasattr(self._engine, '_reputation') else None
            nav_topology = self._engine.cm.get_global_topology()
            nav_suspect = self.manager.reputation_navigation_suspect(rep_module, my_id=self._engine.addr, topology=nav_topology)
            try:
                current_neighbors = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
            except Exception:
                current_neighbors = []
            reputation_points_elsewhere = (
                nav_suspect is not None
                and str(nav_suspect) != str(self._engine.addr)
                and nav_suspect not in current_neighbors
                and not self.manager.is_visited(nav_suspect)
            )
            if reputation_points_elsewhere:
                logging.info(
                    f"[Honeypot] 🧭 Local threat is a victim, but reputation flags non-neighbor suspect "
                    f"{nav_suspect}. Allowing pivot to approach the real attacker."
                )
                self._allow_pivot_for_indirect_threats = True
            elif self._has_pending_direct_attacker_candidate() and self._pending_hold_streak < self.PENDING_HOLD_MAX_ROUNDS:
                self._pending_hold_streak += 1
                logging.info(
                    "[Honeypot] ⚠️ Threat detected via victims/echoes, but a direct baseline attacker "
                    "candidate is still under active investigation. Holding position."
                )
                self._allow_pivot_for_indirect_threats = False
            else:
                if self._pending_hold_streak >= self.PENDING_HOLD_MAX_ROUNDS:
                    # A candidate that stays "pending" this long is a victim/relay, not the source (20-node
                    # pilot: the honeypot held position 92 rounds next to a victim and never convicted).
                    logging.info(f"[Honeypot] ⏱️ Candidate held {self._pending_hold_streak} rounds without conviction; resuming the search.")
                self._pending_hold_streak = 0
                logging.info(f"[Honeypot] ⚠️ Threat detected via victims/echoes but source not found. Allowing pivot search...")
                self._allow_pivot_for_indirect_threats = True

        if not self.threat_confirmed_locally and (not threat_detected_this_round or self._allow_pivot_for_indirect_threats):
            logging.info(
                f"[Honeypot] 🔁 Pivot eligible (threat_detected={threat_detected_this_round}, "
                f"allow_pivot={self._allow_pivot_for_indirect_threats}). Scheduling DFS pivot check."
            )
            # Schedule pivot asynchronously to avoid blocking learning cycle
            asyncio.create_task(self._check_and_react_to_pivot())

        # Detectar y reaccionar al pivotaje del atacante
        if self.threat_confirmed_locally and self._attacker_pivoting_enabled:
            asyncio.create_task(self._detect_and_react_to_attacker_pivot())

    def _known_convicted(self):
        """Attackers already convicted anywhere in the network (by this holder, or announced to this node by a
        KILL ORDER / unlearning hint): never investigated or convicted again, also after the role pivots."""
        known = set(getattr(self, "_containment_started_for", set()))
        known |= set(getattr(self._engine, "_unlearning_done_for", set()) or ())
        known |= set(getattr(self._engine, "_all_convicted_attackers", set()) or ())
        if getattr(self._engine, "_convicted_attacker", None):
            known.add(self._engine._convicted_attacker)
        return known

    def _should_resume_search(self, threat_detected_this_round, already_contained):
        """Multi-attacker support: after the grace period that follows a conviction, residual attack evidence
        (a non-contained neighbour with the poison signature, or reputation pointing at another silent suspect)
        sustained for RESUME_STREAK rounds means another attacker is active."""
        if "no_resume" in self._engine._strategy_flags() or not getattr(self, "_containment_started_for", None):
            return False
        start = getattr(self, "_containment_round", None)
        if start is None or int(self._engine.round or 0) < start + self.RESUME_GRACE_ROUNDS:
            return False
        evidence = bool(threat_detected_this_round)
        if not evidence:
            try:
                nav = self.manager.reputation_navigation_suspect(
                    getattr(self._engine, "_reputation", None), my_id=self._engine.addr,
                    topology=self._engine.cm.get_global_topology())
            except Exception:
                nav = None
            evidence = nav is not None and nav not in already_contained and str(nav) != str(self._engine.addr)
        self._residual_streak = getattr(self, "_residual_streak", 0) + 1 if evidence else 0
        return self._residual_streak >= self.RESUME_STREAK

    def _has_pending_direct_attacker_candidate(self) -> bool:
        """
        Returns True when a baseline neighbor is already showing a strong direct-contact
        attacker signature, but has not yet been finalized as MALICIOUS.
        """
        if not getattr(self, "_baseline_neighbors", None):
            return False

        tracking = getattr(self.manager, "neighbor_tracking", {}) or {}
        for node_id in self._baseline_neighbors:
            state = tracking.get(node_id, {}) or {}
            status = state.get("status", "TESTING")
            rounds_tested = int(state.get("rounds_tested", 0))
            suspicious_count = int(state.get("suspicious_count", 0))
            max_compliant_seen = float(state.get("max_compliant_seen", 0.0))
            last_sr = float(state.get("last_sr", 0.0))
            last_hr = float(state.get("last_hr", 1.0))

            if (
                status != "MALICIOUS"
                and rounds_tested >= 2
                and suspicious_count >= 1
                and last_sr >= 0.70
                and last_hr <= 0.20
                and max_compliant_seen >= 0.02
            ):
                return True
        return False

    async def _maybe_false_alarm(self):
        """Cost-of-a-false-positive experiment ("false_alarm" modifier, run without attack): at
        FALSE_ALARM_ROUND the honeypot convicts an honest neighbour and the configured recovery runs."""
        if "false_alarm" not in self._engine._strategy_flags() or getattr(self, "_false_alarm_done", False):
            return
        # Only the honeypot active at the alarm round fires: without an attacker the role keeps pivoting
        # and every new holder would otherwise convict someone again (15 convictions observed).
        # Exactly one alarm: only at FALSE_ALARM_ROUND and only by a honeypot that already held the role before
        # it (without an attacker the role keeps pivoting; in the re-run the role moved within round 30 and the
        # new holder, the falsely accused node itself, raised a second alarm).
        # Fires at the first round in [FALSE_ALARM_ROUND, FALSE_ALARM_ROUND + 10] held by a honeypot that had the role
        # since an earlier round (with the exact-round rule the alarm never fired in 2 of 3 HPv12 runs because the role
        # moved precisely at round 30); later holders are stopped by the guard below once the alarm has propagated.
        rnd = int(self._engine.round or 0)
        if not self.FALSE_ALARM_ROUND <= rnd <= self.FALSE_ALARM_ROUND + 10 or self._activated_round >= rnd:
            return
        # A node that already took part in a (false) conviction, as convictor, cleaner or accused, does not
        # raise another one: in the r1 re-run the accused node received the role and accused someone else.
        if getattr(self._engine, "_convicted_attacker", None) or getattr(self._engine, "_named_as_attacker", False):
            return
        self._false_alarm_done = True
        neighbors = sorted(await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False))
        if not neighbors:
            return
        victim = neighbors[0]
        logging.critical(f"[Honeypot] 🧪 FALSE-ALARM TEST: convicting honest neighbour {victim} at round {self._engine.round}.")
        asyncio.create_task(self._execute_containment_protocol(victim))

    async def _execute_containment_protocol(self, attacker_id):
        """
        Envía la orden 'BLOCK_NEIGHBOR' a los nodos VECINOS del atacante.
        Use la topología global para identificarlos.

        IDEMPOTENCY: once containment has been initiated for a given attacker, later
        calls (the manager re-detects the same frozen MALICIOUS state every cycle,
        since analyze_neighbor short-circuits and stops updating rounds_tested once
        status == "MALICIOUS") must not re-run the connect/broadcast steps. Without
        this guard, extended_learning_cycle() re-invokes this method every ~2 minutes
        for the lifetime of the run, repeatedly reconnecting to the attacker's
        neighbors and re-sending KILL ORDER with no progress (observed 2026-07-22
        MNIST-10-1-Reset: re-detected every cycle for 1h20+, reset never scheduled).
        """
        if not hasattr(self, "_containment_started_for"):
            self._containment_started_for = set()
        if attacker_id in self._containment_started_for:
            logging.debug(f"[Honeypot] Containment already initiated for {attacker_id}; skipping re-run.")
            return
        if attacker_id in self._known_convicted():
            # Already convicted elsewhere (announced by a KILL ORDER / hint): every detection path, including the
            # DFS one, must not trigger a second containment and reset (observed with two attackers).
            logging.info(f"[Honeypot] {attacker_id} was already convicted in the network; skipping re-containment.")
            self._containment_started_for.add(attacker_id)
            return
        self._containment_started_for.add(attacker_id)
        self._containment_round = int(self._engine.round or 0)
        self._residual_streak = 0

        logging.info(f"[Honeypot] 🛡️ INITIATING CONTAINMENT against {attacker_id}")

        # Block the attacker locally as well: the KILL ORDER below skips this node itself, so without
        # this the DecoyNode keeps aggregating the convicted attacker and propagates its poison.
        try:
            reputation = getattr(self._engine, "_reputation", None)
            if reputation is not None and hasattr(reputation, "force_block"):
                reputation.force_block(attacker_id)
            else:
                self._engine.blacklist.add(attacker_id)
        except Exception as e:
            logging.warning(f"[Honeypot] Could not block {attacker_id} locally: {e}")

        # 1. Obtener la topología GLOBAL para saber quiénes son los vecinos del atacante
        topology = self._engine.cm.get_global_topology()

        targets = set()
        if topology and attacker_id in topology:
            # Los vecinos del atacante (según el chisme global)
            targets.update(topology[attacker_id])
            logging.info(f"[Honeypot] Identified victims via topology: {targets}")
        else:
            # Fallback: Si no hay info, avisamos a nuestros vecinos (mejor que nada)
            logging.warning(f"[Honeypot] Topology info missing for {attacker_id}. Alerting local neighbors.")
            targets.update(await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False))

        # 2. Conectar temporalmente con los vecinos del atacante para mantener inferencia
        #    y poder propagar contención con alcance. Esta es la ÚNICA mutación permitida.
        try:
            self._engine.config.set_runtime_topology_override(True)
            for neighbor in targets:
                if neighbor == self._engine.addr:
                    continue
                if neighbor == attacker_id:
                    continue
                await self._engine.cm.connect(neighbor, direct=True, priority="high")
        except Exception as e:
            logging.warning(f"[Honeypot] Error creating containment support links: {e}")
        finally:
            self._engine.config.set_runtime_topology_override(False)

        # 3. Enviar la orden de bloqueo
        # Incluimos el honey_map (y el patch_size del trigger) usado en esta epoch para que
        # cada nodo receptor pueda reconstruir localmente el trap dataset D^(t)_trap
        # (HoneyDataset envolviendo SU PROPIO dataset benigno) y así aplicar unlearning
        # guiado por honeypot (p.ej. gradient-ascent) sin depender de los datos del HoneyNode.
        honey_map = None
        patch_size = 4
        verified_round = None
        local_streak_required = None
        dominant_target = None
        contamination_rounds = None
        try:
            honey_map = dict(self.manager.current_map) if getattr(self.manager, "current_map", None) else None
            if getattr(self.manager, "detector", None) is not None:
                patch_size = getattr(self.manager.detector, "patch_size", 4)
            # SISA-style unlearning needs to know how far back to roll: verified_round is the
            # round the attack was CONFIRMED, and it took local_streak_required consecutive
            # rounds of sustained signature to get there (see _confirm_malicious), so
            # verified_round - local_streak_required approximates when contamination began.
            tracking = getattr(self.manager, "neighbor_tracking", {}) or {}
            attacker_state = tracking.get(attacker_id, {})
            verified_round = attacker_state.get("verified_round")
            local_streak_required = getattr(self.manager, "LOCAL_STREAK_REQUIRED", None) or 4
            # Honeypot-guided unlearning needs the specific class the attacker's poisoned
            # predictions concentrate on (measured in HoneyDetector.check(), tracked as
            # last_dominant_target in manager.py's per-neighbor state), so the forget set
            # can be directed at the actual measured (trigger, source_class) -> dominant_target
            # association instead of a generic hypothesis about what was poisoned.
            dominant_target = attacker_state.get("last_dominant_target")
            # How long the honeypot has actually been auditing this suspect before conviction
            # (rounds_tested), a better proxy for real contamination exposure than the fixed
            # local_streak_required constant — used to scale unlearning correction effort to
            # how long the poison signal was actually present, rather than a flat budget for
            # every conviction regardless of how long it took to confirm.
            contamination_rounds = attacker_state.get("rounds_tested")
        except Exception as e:
            logging.warning(f"[Honeypot] Could not read honey_map/patch_size/verified_round/dominant_target/rounds_tested for block_neighbor payload: {e}")

        # v11 "trigger_inv": reconstruct the attacker's real trigger from the attacker's own model (the
        # honeypot kept receiving it while auditing) and ship it with the KILL ORDER.
        trigger_payload = None
        if "trigger_inv" in self._engine._strategy_flags() and dominant_target is not None:
            att = self._engine._last_neighbor_models.get(attacker_id)
            if att is not None:
                try:
                    from nebula.core import unlearning_v11 as v11
                    trig = await asyncio.to_thread(v11.invert_trigger, self._engine, att[0], int(dominant_target))
                    if trig:
                        self._engine._recovered_trigger = trig
                        trigger_payload = v11.trigger_to_payload(trig)
                        logging.warning(
                            f"[Unlearn-v11] 🔍 Trigger inverted from the attacker's model: target {trig['target']}, "
                            f"ASR {trig['asr']:.2%} (attacker clean target rate {trig['clean_target_rate']:.2%}), "
                            f"mask L1 {trig['mask_l1']:.4f}."
                        )
                except Exception as e:
                    logging.warning(f"[Unlearn-v11] Trigger inversion failed: {e}")
            else:
                logging.warning("[Unlearn-v11] No attacker model held by the honeypot; cannot invert the trigger.")

        # v12 "head_reset": one shared seed so that every node re-initialises its classifier identically.
        head_reset_seed = head_reset_round = None
        if "head_reset" in self._engine._strategy_flags():
            head_reset_seed = (abs(hash(attacker_id)) + int(self._engine.round or 0)) % (2**31)
            self._engine._head_reset_seed = head_reset_seed
            # Agreed reset round: the hint flood reaches the whole network well within two rounds.
            head_reset_round = int(self._engine.round or 0) + self.HEAD_RESET_DELAY_ROUNDS
            self._engine._head_reset_round = head_reset_round
            # Reset depth from the attacker's degree in the known topology: a densely connected attacker leaves the
            # trigger in every layer of every node, so the whole model is re-initialised (with the same shared seed).
            n_nodes = int(self._config.participant.get("scenario_args", {}).get("n_nodes") or 0)
            degree = len(set(targets) - {attacker_id})
            frac = degree / max(1, n_nodes - 1) if n_nodes else 0.0
            self._engine._head_reset_depth = "full" if frac >= self.FULL_RESET_DEGREE else "deep"
            logging.warning(f"[Unlearn-v12] Attacker degree {degree}/{max(1, n_nodes - 1)} ({frac:.2f}) -> "
                            f"{self._engine._head_reset_depth} reset.")

        block_payload = {
            "type": "block_neighbor",
            "head_reset_seed": head_reset_seed,
            "head_reset_round": head_reset_round,
            "head_reset_depth": getattr(self._engine, "_head_reset_depth", "deep"),
            "trigger": trigger_payload,
            "attacker_id": attacker_id,
            "honey_map": honey_map,
            "patch_size": patch_size,
            "verified_round": verified_round,
            "local_streak_required": local_streak_required,
            "dominant_target": dominant_target,
            "contamination_rounds": contamination_rounds,
            # Nodes being cleaned (victims + this honeypot): excluded from each other's reseed.
            "cleanup_set": sorted((set(targets) - {attacker_id}) | {self._engine.addr}),
        }
        content = json.dumps(block_payload, sort_keys=True)
        self._engine._cleanup_set = set(block_payload["cleanup_set"])
        self._engine._convicted_attacker = attacker_id
        self._engine.start_honeypot_audit(dominant_target, block_payload["cleanup_set"])

        # The DecoyNode's own clean model also aggregated the attacker before conviction, but it never
        # receives the KILL ORDER it sends, so run the configured recovery (unlearning) on it locally too.
        # Scheduled as a task: it takes the training lock, which may be held by the caller's cycle.
        if honey_map:
            async def _local_recovery():
                # Same propagation as the KILL ORDER receivers (honeypot-guided only), relayed first.
                await self._engine._forward_unlearn_hint(
                    attacker_id, honey_map, patch_size, verified_round,
                    local_streak_required or 4, dominant_target, contamination_rounds,
                    exclude={attacker_id} | set(targets),
                )
                await self._engine._maybe_run_unlearning(
                    honey_map,
                    patch_size,
                    verified_round=verified_round,
                    local_streak_required=local_streak_required or 4,
                    dominant_target=dominant_target,
                    contamination_rounds=contamination_rounds,
                )
            asyncio.create_task(_local_recovery())

        for neighbor in targets:
            if neighbor == self._engine.addr:
                continue
            if neighbor == attacker_id:
                continue

            logging.warning(f"[Honeypot] 📤 Sending KILL ORDER to {neighbor}: 'Block {attacker_id}'")
            # Under honeypot-guided recovery the victim is now being cleaned, not audited: stop
            # sending it the bait model (see Engine.honeypot_no_bait / propagator._propagate).
            if self._engine._get_sanitization_strategy() == "honeypot_guided" or "bait_stop" in self._engine._strategy_flags():
                self._engine.honeypot_no_bait.add(neighbor)

            msg = self._engine.cm.create_message(
                "control",
                "block_neighbor",
                log=content
            )
            asyncio.create_task(self._deliver_kill_order(neighbor, msg, attacker_id))

        # 4. RECOVERY STRATEGY: block-then-reset vs block-then-continue.
        # Controlled by the honeypot's `global_reset` flag (default False = continue training).
        # When True, after blocking we also broadcast a coordinated model_reset_flood so every
        # node restores its SYNC_SEED initial weights next round and re-trains from scratch
        # WITHOUT the poison. When False, the network simply keeps training from where it is.
        # This is the experiment knob for the reset-vs-continue comparison.
        if self._global_reset_enabled():
            # Emit the coordinated reset ONCE per attacker. _execute_containment_protocol runs
            # every round (KILL ORDERs are re-broadcast for durability), so without this guard the
            # reset re-fires each round and repeatedly wipes the model — the network never
            # converges (observed 2026-07-13 EMNIST edge0.5: reset fired 74× and pinned accuracy
            # at ~0.10). Track which attackers we've already reset for.
            if not hasattr(self, "_reset_broadcast_for"):
                self._reset_broadcast_for = set()
            if attacker_id not in self._reset_broadcast_for:
                self._reset_broadcast_for.add(attacker_id)
                await self._broadcast_model_reset(attacker_id)
            else:
                logging.debug(f"[Honeypot] Reset already broadcast for {attacker_id}; not re-firing.")
        else:
            logging.info("[Honeypot] ♻️ Recovery mode = CONTINUE (global_reset disabled). Network keeps training post-block.")

    async def _deliver_kill_order(self, neighbor, msg, attacker_id, wait_timeout=60.0, resends=3, resend_interval=15.0):
        """Send a KILL ORDER once the link to `neighbor` exists, then re-send it a few times.

        cm.send_message silently drops messages to addresses without an established connection.
        In sparse topologies the attacker's victims are not the DecoyNode's neighbours, so the link
        is opened by _execute_containment_protocol right before sending and is not ready yet
        (observed CIFAR10 p=0.2: every order lost, victims aggregated the attacker for ~96 rounds).
        Receivers deduplicate per attacker, so the re-sends only add delivery durability.
        """
        cm = self._engine.cm
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_timeout
        while neighbor not in cm.connections:
            if loop.time() >= deadline:
                logging.error(f"[Honeypot] ❌ KILL ORDER to {neighbor} not delivered: no connection after {wait_timeout:.0f}s")
                return
            await asyncio.sleep(0.5)
        for attempt in range(1, resends + 1):
            if neighbor in cm.connections:
                await cm.send_message(neighbor, msg)
                logging.info(f"[Honeypot] 📬 KILL ORDER delivered to {neighbor} (block {attacker_id}, attempt {attempt}/{resends})")
            if attempt < resends:
                await asyncio.sleep(resend_interval)

    def _global_reset_enabled(self) -> bool:
        """Read the honeypot's global_reset flag from config (default False = continue)."""
        # An explicit sanitization_strategy overrides the legacy boolean (the dropdown sends
        # global_reset=False together with sanitization_strategy="global_reset"); delegate to the
        # engine so the honeypot and the rest of the nodes agree on the strategy.
        try:
            return self._engine._get_sanitization_strategy() == "global_reset"
        except Exception as e:
            logging.warning(f"[Honeypot] Could not resolve sanitization strategy: {e}. Falling back to flag.")
        try:
            part = self._engine.config.participant
            for key in ("honeypot_args",):
                v = part.get(key, {})
                if isinstance(v, dict) and "global_reset" in v:
                    return bool(v["global_reset"])
            # Fallback location: defense_args.honeypot
            v = part.get("defense_args", {}).get("honeypot", {})
            if isinstance(v, dict) and "global_reset" in v:
                return bool(v["global_reset"])
        except Exception as e:
            logging.warning(f"[Honeypot] Could not read global_reset flag: {e}. Defaulting to CONTINUE.")
        return False

    async def _broadcast_model_reset(self, attacker_id):
        """
        Broadcast a COORDINATED model_reset_flood so all nodes reinitialize to SYNC_SEED
        weights at the same round (round+1), after the attacker has been blocked. This is the
        RESET recovery mode. Reset is scheduled (target_round) so every node resets in lockstep.
        """
        try:
            current_round = int(getattr(self._engine, 'round', 0) or 0)
            target_round = current_round + 1
            payload = {
                "type": "model_reset_flood",
                "source_honeypot": self._engine.addr,
                "round": current_round,
                "target_round": target_round,
                "blocked": attacker_id,
            }
            content = json.dumps(payload, sort_keys=True)
            logging.warning(
                f"[Honeypot] 🔄 Recovery mode = RESET. Broadcasting coordinated MODEL RESET "
                f"(target_round={target_round}) after blocking {attacker_id}."
            )
            neighbors = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
            for neighbor in neighbors:
                if neighbor == attacker_id:
                    continue  # never tell the attacker to reset
                msg = self._engine.cm.create_message("control", "model_reset_flood", log=content)
                asyncio.create_task(self._engine.cm.send_message(neighbor, msg))
            # Also apply the reset locally (schedule for the same target round).
            self._engine._pending_reset_round = target_round
        except Exception as e:
            logging.error(f"[Honeypot] Error broadcasting model reset: {e}", exc_info=True)

    async def _check_and_react_to_pivot(self):
        """
        NUEVA ESTRATEGIA DFS (Depth-First Search):

        1. En cada nodo donde el honeypot llega, analiza sus vecinos
        2. Si un vecino es SILENT + MALICIOUS (en honeymap) → ES EL ATACANTE
        3. Si no, selecciona un vecino para pivotar (sin retroceder)
        4. El honeypot avanza en profundidad hasta encontrar al atacante
        """
        if not self._is_honeypot_active():
            logging.info("[HONEYPOT DFS] Inactive honeypot behavior. Skipping stale pivot task.")
            return

        current_round = getattr(self._engine, 'round', 0)

        # SAFETY: If we've retired, don't do anything with pivot logic
        if getattr(self._engine, 'has_served_as_honeypot', False) and not isinstance(self._engine.rb, HoneypotRoleBehavior):
            logging.info(f"[HONEYPOT] Already retired from honeypot role. Ignoring pivot request.")
            return

        # Only pivot ONCE per round
        if current_round == self._last_pivot_round:
            logging.info(f"[HONEYPOT DFS] ⏭️ Skipping pivot: already pivoted in round {current_round}.")
            return

        # Solo actuamos al final de la Ronda 2 (para saltar en la 3)
        if current_round < 2:
            logging.info(f"[HONEYPOT DFS] ⏳ Skipping pivot: round {current_round} < 2.")
            return

        logging.info(f"[HONEYPOT DFS] ===== ROUND {current_round} - SEARCH PHASE =====")

        # 1. OBTENER VECINOS Y SUS MODELOS
        neighbors = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
        topology = self._engine.cm.get_global_topology()

        if not neighbors:
            logging.warning("[HONEYPOT DFS] No neighbors found. Cannot pivot.")
            return

        # 2. RECOLECTAR MODELOS DE VECINOS
        neighbors_models = {}
        updates_storage = self._engine.aggregator.us.us if hasattr(self._engine, 'aggregator') else {}

        try:
            self._engine.trainer.datamodule.setup("fit")
            val_loader = self._engine.trainer.datamodule.val_dataloader()
            clean_batch = next(iter(val_loader))
        except:
            clean_batch = None

        logging.info(f"[HONEYPOT DFS] Analyzing {len(neighbors)} neighbors: {neighbors}")

        known = self._known_convicted()
        for node_id in neighbors:
            if node_id in known:
                # Already convicted and contained: re-finding it kept the honeypot pinned after resuming the
                # search (2-attacker reps r2-r3: 60 re-detections of the first attacker, second never reached).
                continue
            if node_id in updates_storage and updates_storage[node_id]:
                update_tuple = updates_storage[node_id]
                if len(update_tuple) >= 1 and update_tuple[0] and hasattr(update_tuple[0], 'model'):
                    neighbors_models[node_id] = update_tuple[0].model
                    logging.info(f"[HONEYPOT DFS]   ✓ Got model from {node_id}")

        if not neighbors_models:
            logging.warning("[HONEYPOT DFS] No models available from neighbors.")
            return

        # 3. ANALIZAR VECINOS USANDO DFS
        attacker_found, pivot_decision = self.manager.analyze_neighbors_at_current_node(
            neighbors_models=neighbors_models,
            reputation_module=self._engine._reputation if hasattr(self._engine, '_reputation') else None,
            came_from=self._last_pivot_source,  # No retroceder
            my_neighbors=set(neighbors)  # Pasar los vecinos para verificar quién reporta
        )

        if attacker_found and pivot_decision in known:
            attacker_found = False
        if attacker_found:
            logging.critical(f"[HONEYPOT DFS] 🎯 ATTACKER FOUND: {pivot_decision}")
            self.threat_confirmed_locally = True
            self.consecutive_clean_rounds = 0
            # Ejecutar protocolo de contención
            await self._execute_containment_protocol(pivot_decision)
            return

        # PRIORITY NAVIGATION: if reputation clearly flags a silent attacker that is NOT our
        # neighbor, travel STRAIGHT toward it (shortest path) instead of wandering the topology
        # with blind DFS. This is the difference between reaching the attacker in ~1 hop/level
        # vs the 76-round blind migration seen in 2026-07-08 10:49. Reputation is used ONLY to
        # choose the destination; conviction still happens locally once we are adjacent.
        if await self._try_approach_reputation_suspect(topology, neighbors, current_round):
            return

        if pivot_decision == getattr(self.manager, "HOLD_POSITION", "__HOLD__"):
            # BEFORE honouring HOLD: if reputation clearly points at a silent attacker that is
            # NOT our neighbor (sparse topology), do NOT get hypnotized holding next to a local
            # victim — travel toward the real attacker so we can measure it directly. Reputation
            # is used ONLY to pick the destination (navigation), never to convict. This must run
            # before the HOLD return (the 2026-07-08 07:33 failure: HOLD short-circuited the
            # navigation and the honeypot never approached the attacker).
            approached = await self._try_approach_reputation_suspect(topology, neighbors, current_round)
            if approached:
                return
            logging.info("[HONEYPOT DFS] ⏸️ Manager requested HOLD. Skipping pivot this round.")
            return

        # 4. SI NO ENCONTRAMOS ATACANTE, SELECCIONAR SIGUIENTE DIRECCIÓN
        next_pivot = None
        temporarily_unavailable_targets = self._get_temporarily_unavailable_forward_targets()
        if pivot_decision and pivot_decision not in (
            getattr(self.manager, "BACKTRACK_REQUIRED", "__BACKTRACK__"),
            getattr(self.manager, "HOLD_POSITION", "__HOLD__"),
        ):
            if pivot_decision in temporarily_unavailable_targets:
                logging.info(
                    f"[HONEYPOT DFS] 🚧 Manager suggested {pivot_decision}, but it is temporarily unavailable. "
                    "Searching alternative forward branch first."
                )
            else:
                next_pivot = pivot_decision
        else:
            next_pivot = self.manager.get_dfs_pivot_direction(
                topology=topology,
                my_id=self._engine.addr,
                came_from=self._last_pivot_source,
                exclude_nodes=temporarily_unavailable_targets | set(self.manager.visited_history),
            )

        # ACTIVE APPROACH (sparse-topology reach fix): if blind DFS found no forward direction,
        # or before wandering, steer toward the reputation-flagged silent suspect so the honeypot
        # becomes a DIRECT NEIGHBOR of the attacker and can run local+reputation conviction there.
        # Reputation is used ONLY to choose the travel destination, not to convict.
        if next_pivot is None:
            rep_module = self._engine._reputation if hasattr(self._engine, '_reputation') else None
            nav_suspect = self.manager.reputation_navigation_suspect(rep_module, my_id=self._engine.addr, topology=topology)
            if nav_suspect and str(nav_suspect) != str(self._engine.addr) and not self.manager.is_visited(nav_suspect):
                approach_hop = self.manager.next_hop_towards(
                    topology=topology,
                    my_id=self._engine.addr,
                    target_id=nav_suspect,
                    avoid=self.manager.get_confirmed_malicious_nodes(),
                )
                if approach_hop and approach_hop in neighbors:
                    logging.info(
                        f"[HONEYPOT DFS] 🧭 Approaching reputation suspect {nav_suspect} via next hop {approach_hop}."
                    )
                    next_pivot = approach_hop

        if next_pivot is None and temporarily_unavailable_targets:
            next_pivot = self.manager.get_dfs_pivot_direction(
                topology=topology,
                my_id=self._engine.addr,
                came_from=self._last_pivot_source,
                exclude_nodes=temporarily_unavailable_targets | set(self.manager.visited_history),
            )

        if next_pivot:
            logging.info(f"[HONEYPOT DFS] 🚀 Pivoting to {next_pivot} (DFS deepening)")
            self._last_pivot_round = current_round
            self._last_pivot_source = self._engine.addr  # Recordar de dónde vinimos

            # Registrar visita del nodo actual y del destino antes de enviar la transferencia,
            # para evitar que el DFS vuelva al destino desde el nodo actual si el handover falla
            self.manager.register_visit(self._engine.addr)
            self.manager.register_visit(next_pivot)

            await self._pivot_to(next_pivot, mode="forward")
        else:
            forward_candidates = []
            if topology and self._engine.addr in topology:
                forward_candidates = [
                    node_id
                    for node_id in topology[self._engine.addr]
                    if node_id != self._last_pivot_source and not self.manager.is_visited(node_id)
                ]
            temporarily_blocked_candidates = [
                node_id for node_id in forward_candidates
                if node_id in temporarily_unavailable_targets
            ]
            if temporarily_blocked_candidates:
                logging.info(
                    f"[HONEYPOT DFS] ⏳ Holding position instead of backtracking: unvisited forward candidates "
                    f"{temporarily_blocked_candidates} are temporarily unavailable."
                )
                return
            # PROXIMITY GUIDANCE: before backtracking blindly, if we have a locked attacker
            # target that is still unconvicted and not yet reached, steer toward it via the
            # shortest topological path — even re-treading visited nodes. This prevents the
            # honeypot from getting stranded far from a known attacker (the 16:52:44 failure).
            locked = getattr(self.manager, "locked_target", None)
            if (
                locked
                and str(locked) != str(self._engine.addr)
                and not self.manager.is_visited(locked)
            ):
                approach_hop = self.manager.next_hop_towards(
                    topology=topology,
                    my_id=self._engine.addr,
                    target_id=locked,
                    avoid=self.manager.get_confirmed_malicious_nodes(),
                )
                if approach_hop and approach_hop in neighbors:
                    logging.info(
                        f"[HONEYPOT DFS] 🧭 Dead end at {self._engine.addr}, but locked attacker "
                        f"{locked} not yet reached. Approaching via next hop {approach_hop}."
                    )
                    self._last_pivot_round = current_round
                    await self._pivot_to(approach_hop, mode="forward")
                    return

            backtrack_target = self._get_backtrack_target()
            if backtrack_target and backtrack_target in neighbors:
                logging.info(
                    f"[HONEYPOT DFS] ↩️ Dead end at {self._engine.addr}. "
                    f"Backtracking to previous honeypot {backtrack_target}."
                )
                self._last_pivot_round = current_round
                await self._pivot_to(backtrack_target, mode="backtrack")
            else:
                logging.warning("[HONEYPOT DFS] ⚠️ No valid pivot direction found and no backtrack target available.")
                # Unlock target to allow recalculation
                self.manager.locked_target = None

    async def _try_approach_reputation_suspect(self, topology, neighbors, current_round):
        """
        Navigate one hop toward the reputation-flagged silent attacker if it is not our neighbor.

        Reputation is used ONLY to pick the destination (navigation), never to convict. Returns
        True if it initiated an approach pivot (caller should stop), False otherwise. This lets
        the honeypot escape a HOLD next to a local victim and travel to the real attacker in
        sparse topologies (fixes the 2026-07-08 07:33 stall).
        """
        rep_module = self._engine._reputation if hasattr(self._engine, '_reputation') else None
        nav_suspect = self.manager.reputation_navigation_suspect(rep_module, my_id=self._engine.addr, topology=topology)
        if not nav_suspect or str(nav_suspect) == str(self._engine.addr):
            return False
        # If the suspect is already our direct neighbor, we don't travel — we stay and measure it
        # locally (the normal conviction path handles it). Only navigate when it's NOT adjacent.
        if nav_suspect in (neighbors or []):
            return False
        # SAFETY vs noisy navigation: if a DIRECT neighbor already shows a strong local attack
        # signature (building local_streak with clashes & 0% bait), the attacker may be right in
        # front of us — do NOT abandon it to chase a possibly-noisy far reputation suspect.
        for nb in (neighbors or []):
            st = self.manager.neighbor_tracking.get(nb, {})
            if (
                max(int(st.get("semantic_malicious_streak", 0)), int(st.get("extreme_streak", 0))) >= 2
                and int(st.get("clash_count", 0)) >= 3
                and float(st.get("max_compliant_seen", 1.0)) < 0.02
            ):
                logging.info(
                    f"[HONEYPOT DFS] 🧭 Skipping reputation navigation to {nav_suspect}: direct neighbor {nb} "
                    f"already shows a strong local attack signature — staying to measure it."
                )
                return False
        if self.manager.is_visited(nav_suspect):
            return False
        approach_hop = self.manager.next_hop_towards(
            topology=topology,
            my_id=self._engine.addr,
            target_id=nav_suspect,
            avoid=self.manager.get_confirmed_malicious_nodes(),
        )
        if not approach_hop or approach_hop not in (neighbors or []):
            return False
        logging.info(
            f"[HONEYPOT DFS] 🧭 Approaching reputation suspect {nav_suspect} via next hop {approach_hop} "
            f"(overriding local HOLD to reach the real attacker)."
        )
        self._last_pivot_round = current_round
        self._last_pivot_source = self._engine.addr
        self.manager.register_visit(self._engine.addr)
        self.manager.register_visit(approach_hop)
        await self._pivot_to(approach_hop, mode="forward")
        return True

    async def _pivot_to(self, candidate, mode="forward"):
        if not self._is_honeypot_active():
            logging.info("[Honeypot] Inactive honeypot behavior. Refusing stale pivot request.")
            return

        self._ensure_current_in_path()
        logging.info(f"[Honeypot] 👋 Pivoting to {candidate} (mode={mode}).")
        self._last_pivot_target = candidate
        self._handover_mode = mode

        # Never open a second handover while one is pending, unless it has been pending for
        # HANDOVER_TIMEOUT_ROUNDS: the transfer or its ACK was lost (e.g. an intermittent link) and the
        # DecoyNode would otherwise stay frozen for the rest of the run. Then clear it and retry.
        if getattr(self._engine, "_waiting_honeypot_handover", False):
             HANDOVER_TIMEOUT_ROUNDS = 3
             since = getattr(self._engine, "_handover_pending_since_round", None)
             now = getattr(self._engine, "round", None)
             if since is None or now is None or now - since < HANDOVER_TIMEOUT_ROUNDS:
                 logging.info("[Honeypot] ⏳ Handover already pending. Skipping duplicate transfer.")
                 return
             logging.warning(
                 f"[Honeypot] ⌛ Handover pending since round {since} without ACK (now {now}). "
                 "Assuming it was lost; clearing it and retrying."
             )
             self._engine._waiting_honeypot_handover = False
             self._engine._handover_pending_since_round = None
             if hasattr(self._engine, "rb"):
                 self._engine.rb._pending_handover_id = None
                 self._engine.rb._pending_pivot_candidate = None
                 self._engine.rb._pending_honeypot_epoch = None
                 self._engine.rb._pending_handover_mode = None

        # Check if connected (Do not force new connections)
        if candidate not in self._engine.cm.connections:
             logging.warning(f"[Honeypot] ⚠️ Next hop {candidate} is NOT in active connections. Cannot pivot yet.")
             # We do not retire. We keep the role and try again next time this method is called.
             return

        # Never transfer the honeypot role to a confirmed attacker node.
        nt = self.manager.neighbor_tracking.get(candidate, {})
        if nt.get("status") == "MALICIOUS" and not nt.get("carrier_suspect", False):
            logging.error(
                f"[Honeypot] ⛔ Refusing pivot to confirmed MALICIOUS node {candidate}. "
                "Aborting transfer to prevent attacker from acquiring honeypot role."
            )
            self._engine.has_served_as_honeypot = False
            return

        # Nor to a node that does not take part in the reputation protocol. The attack source is a
        # reputation sink -- it never accuses anyone and is not an active reporter -- while honest relays
        # report on their neighbours (e.g. node 6 in CIFAR10 p=0.2: accuses_others=8, active_reporter=True),
        # the same behavioural asymmetry the conviction gate uses (manager._reputation_asymmetry), here
        # without requiring accusations yet since the pivot happens before conviction. Observed with a
        # selective backdoor (CIFAR10 p=0.2, 20% poisoning, conviction only at round 24-30): the honeypot
        # pivoted INTO the attacker in 3/3 runs; it then ran the honeypot logic and, in one run, sent
        # forged KILL ORDERs against an honest node and joined 3 honest nodes' aggregation for ~60 rounds.
        try:
            reputation = getattr(self._engine, "_reputation", None)
            asym = self.manager._reputation_asymmetry(candidate, reputation)
            # Only once the protocol is warm (some node already accusing someone): in the first rounds
            # nobody has reported yet, and refusing then would stall legitimate early pivots (a stricter
            # earlier guard did exactly that, 0/7 convictions on CIFAR10 p=0.2, 2026-10-06). A honeypot
            # on a sparse graph only hears its own neighbours' reports, often a single node (node 7 heard
            # only node 6 when it pivoted into the attacker, 2026-10-24), so one reporter is enough.
            latest = getattr(reputation, "latest_accusations", {}) or {}
            reporters = {r for reps in latest.values() for r in reps}
            warm = len(reporters) >= 1
            if warm and asym.get("accuses_others", 0) == 0 and not asym.get("is_active_reporter", False):
                logging.error(
                    f"[Honeypot] ⛔ Refusing pivot to {candidate}: it does not participate in the reputation "
                    f"protocol (accuses_others=0, active_reporter=False, accused_by={asym.get('accused_by', 0)}), "
                    "the behaviour of an attack source, not of an honest relay."
                )
                self._engine.has_served_as_honeypot = False
                return
        except Exception as e:
            logging.warning(f"[Honeypot] Could not check reputation participation of pivot candidate {candidate}: {e}")

        # NOTE (2026-10-06): a stricter guard was tried here (refusing pivot to any node with
        # carrier_suspect or suspicious_count>=3) to stop the attacker from acquiring the honeypot
        # role while held in TESTING/VICTIM CARRIER. Reverted: it also blocks legitimate pivot
        # hops (e.g. node 1 on the CIFAR10 p=0.2 graph, an innocent relay with suspicious_count
        # rising from ordinary gossip of the attack signature), which stalled the pivot chain
        # entirely and broke conviction across the whole CIFAR10 p=0.2 batch (0/7 defended runs
        # convicted). Detection/pivot logic is out of scope right now — the focus is unlearning.

        # Execute Transfer
        self._engine.has_served_as_honeypot = True

        target_state = self.manager.export_state()
        next_epoch = int(getattr(self, "_honeypot_epoch", 0)) + 1
        next_path = list(self._dfs_path_stack)
        if not next_path or next_path[-1] != self._engine.addr:
            next_path.append(self._engine.addr)
        if mode == "forward":
            if candidate != next_path[-1]:
                next_path.append(candidate)
        elif mode == "backtrack":
            if next_path and next_path[-1] == self._engine.addr:
                next_path.pop()
            if not next_path or next_path[-1] != candidate:
                next_path.append(candidate)
        target_state["dfs_path_stack"] = next_path
        target_state["honeypot_epoch"] = next_epoch
        target_state["handover_mode"] = mode
        handover_id = f"{int(asyncio.get_running_loop().time()*1000)}-{random.getrandbits(32):08x}"
        target_state["__handover_id"] = handover_id
        target_state["__handover_mode"] = mode
        target_state["__honeypot_epoch"] = next_epoch
        if hasattr(self._engine, "rb"):
            self._engine.rb._pending_handover_id = handover_id
            self._engine.rb._pending_pivot_candidate = candidate
            self._engine.rb._pending_honeypot_epoch = next_epoch
            self._engine.rb._pending_handover_mode = mode
        payload = json.dumps(target_state)

        log_message = f"HONEYPOT_TRANSFER:{payload}"
        try:
            msg = self._engine.cm.create_message("control", "leadership_transfer", log=log_message)
            await self._engine.cm.send_message(candidate, msg)

            logging.info(f"[Honeypot] 📨 Transfer sent to {candidate}. Waiting for ACK before retiring.")
            # self._defense_active = False # Keep active until confirmed
            self._engine._waiting_honeypot_handover = True
            self._engine._handover_pending_since_round = getattr(self._engine, "round", None)
            # await self.set_next_role(Role.AGGREGATOR) # Removed: Wait for ACK in engine.py
        except Exception as e:
            logging.error(f"[Honeypot] ❌ Failed to send transfer message to {candidate}: {e}")
            self._engine.has_served_as_honeypot = False
            self._engine._waiting_honeypot_handover = False
            if hasattr(self._engine, "rb"):
                self._engine.rb._pending_handover_id = None
                self._engine.rb._pending_pivot_candidate = None
                self._engine.rb._pending_honeypot_epoch = None
                self._engine.rb._pending_handover_mode = None

    async def _revert_to_aggregator(self):
        """Reverts honeypot role back to aggregator after threat containment."""
        try:
            if hasattr(self._engine, "rb"):
                logging.info("[Honeypot] Transforming back to AGGREGATOR role.")
                self._engine.has_served_as_honeypot = True
                await self._engine.rb.set_next_role(Role.AGGREGATOR)

                # 🔄 ROTATION / PATROL LOGIC (User Request: Move to Lowest Reputation)
                logging.info("[Honeypot] No detected threats. Calculating ROTATION to Lowest Reputation Neighbor.")

                neighbors = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)

                best_candidate = None
                min_rep = 1.1  # Max possible rep is 1.0

                reputation_system = getattr(self._engine, "_reputation", None)
                rep_table = reputation_system.get_reputation_table() if reputation_system else {}

                candidates = list(neighbors)
                random.shuffle(candidates)

                found_candidates_log = []
                for cand in candidates:
                    if getattr(self, "previous_honeypot_node", None) == cand and len(candidates) > 1:
                        continue  # Simple backtrack avoidance

                    score = rep_table.get(cand, 0.5)
                    found_candidates_log.append(f"{cand}:{score:.2f}")

                    if score < min_rep:
                        min_rep = score
                        best_candidate = cand

                logging.info(f"[Honeypot] Candidates scores: {found_candidates_log}")

                # Fallback
                if not best_candidate and candidates:
                    best_candidate = random.choice(candidates)
                    logging.info("[Honeypot] Fallback to random candidate.")

                if best_candidate:
                    logging.info(f"[Honeypot] 🧭 Rotating to {best_candidate} (Lowest Rep: {min_rep:.2f}).")
                    asyncio.create_task(self._deploy_honeypot_agent(deploy_to=best_candidate))
                else:
                    logging.warning("[Honeypot] No suitable pivot candidates. Staying.")
        except Exception as e:
            logging.error(f"[Honeypot] Pivot calculation error: {e}")

    def _calculate_pivot_candidate_score(self, neighbor: str, current_rep: float, suspects_feed: list) -> float:
        """
        Calculates the suitability of a neighbor to receive the Honeypot role.
        Strategy:
        1. Base Score = Reputation.
           CRITICAL: The candidate MUST have a GOOD reputation (> 0.2).
           We cannot trust a node with low reputation to be the Honeypot.
        2. Bonus: If this neighbor has detected a malicious node (low score in feedback),
           we want to pivot to them to be closer to the threat.
        """
        # 1. Safety Threshold: Only trust "Good" neighbors
        # User Requirement: "el nodo al que vamos a pivotar tiene que tener buena reputación"
        if current_rep < 0.2:
            # Too risky to transfer Honeypot role to a low-trust node
            # However, lowered to 0.2 to prevent getting stuck in low-info environments
            return -1.0

        score = current_rep

        # 2. Strategic Pivot: Move towards reporters of malicious activity
        # suspects_feed is [(reporter, suspect, score), ...]
        for reporter, suspect, rep_score in suspects_feed:
            if reporter == neighbor:
                # This trustworthy neighbor is reporting a low-reputation node (suspect).
                # Pivoting to 'neighbor' puts the Honeypot next to 'suspect'.
                logging.info(f"[Honeypot] Strategic Pivot: {neighbor} (Rep: {current_rep:.2f}) is reporting suspect {suspect} (Score: {rep_score:.2f}). Boosting.")
                score += 0.8 # Significant bonus to prioritize this strategic move

        # Add small random noise for exploration/tie-breaking
        score += random.uniform(0.0, 0.05)

        # Penalize recently visited nodes to encourage exploration
        if self.manager.is_visited(neighbor):
            logging.info(f"[Honeypot] Candidate {neighbor} is in Patrol Memory (visited recently). Strongly penalizing.")
            score -= 2.0

        return score

    async def _detect_and_react_to_attacker_pivot(self):
        """
        PUNTO CRÍTICO: Detecta si el atacante ha pivotado.

        ESTRATEGIA: El atacante aparece como un nodo HONESTO (rep alta),
        pero luego su reputación CALLA EN PICADA cuando empieza a atacar.

        PRIMARY SIGNAL: ¿Hay un nodo que:
                       - Tenía reputación ALTA (> 0.7)
                       - De repente BAJÓ MUCHO (caída > 0.4 en 1-2 rondas)
                       - Es SILENCIOSO (no reporta)
                       - NO es el nodo amenaza conocido

        Si detectamos → Lanzar honeypot secundaria para INVESTIGAR
        """
        if not self._attacker_pivoting_enabled:
            return

        if not self.threat_confirmed_locally:
            return

        # 1. REGISTRAR el nodo amenaza conocido en el primer round
        reputation_system = getattr(self._engine, "_reputation", None)
        if not reputation_system:
            return

        if not self._known_threat_node:
            if hasattr(self, 'last_confirmed_threat') and self.last_confirmed_threat:
                self._known_threat_node = self.last_confirmed_threat
                logging.info(f"[Honeypot] 📍 Registering initial threat node: {self._known_threat_node}")
                return

        # 2. PRIMARY SIGNAL: ¿HAY UN NODO CON CAÍDA BRUSCA DE REPUTACIÓN?
        rep_table = reputation_system.get_reputation_table()
        new_malicious_node = self._detect_reputation_crash(rep_table, reputation_system)

        if new_malicious_node:
            # ¡¡¡ PIVOTAJE DETECTADO !!!
            logging.critical(f"[Honeypot] 🚨🚨🚨 ATTACKER PIVOT DETECTED!")
            logging.critical(f"   Original threat: {self._known_threat_node}")
            logging.critical(f"   NEW SUSPECT NODE: {new_malicious_node['node']}")
            logging.critical(f"   Reputation crash: {new_malicious_node['prev_rep']:.2f} → {new_malicious_node['current_rep']:.2f}")
            logging.critical(f"   Change: -{new_malicious_node['drop']:.2f} (VERY SUSPICIOUS)")
            logging.critical(f"   Silence: {new_malicious_node['is_silent']} (won't report)")
            logging.critical(f"   Action: Lanzar honeypot secundaria para INVESTIGAR")

            # Registrar para evitar duplicados
            self._secondary_honeypot_candidates.add(new_malicious_node['node'])

            # Lanzar honeypot secundaria para investigar
            await self._spawn_secondary_honeypot_to_investigate(new_malicious_node['node'])
            return

        # 3. SECONDARY SIGNAL: Si no hay pivotaje, ¿el anterior se neutraliza?
        current_rep = rep_table.get(self._known_threat_node, 0.0)
        self._known_threat_reputation_history[self._engine.round] = current_rep

        previous_threat_recovering = self._is_previous_threat_recovering()

        if previous_threat_recovering:
            # El nodo anterior mejora (sin nuevo atacante)
            self._recovery_rounds_counter += 1
            logging.info(f"[Honeypot] ✅ Original threat recovering ({current_rep:.2f}) - Round {self._recovery_rounds_counter}/{self._max_recovery_rounds}")

            if self._recovery_rounds_counter >= self._max_recovery_rounds:
                logging.info(f"[Honeypot] 🎉 Threat fully neutralized! No pivot detected after {self._recovery_rounds_counter} rounds")
                await self._revert_to_aggregator()
        else:
            # No hay ni nuevo atacante ni recuperación del anterior
            self._recovery_rounds_counter = 0
            logging.debug(f"[Honeypot] 🔍 Monitoring... Original threat still present (Rep: {current_rep:.2f})")

    def _is_previous_threat_recovering(self) -> bool:
        """
        ¿El nodo amenaza anterior está RECUPERANDO su reputación?

        Criterios:
        - Reputación ha subido significativamente en últimas 2 rondas
        - Cambio > _pivot_detection_threshold (0.3)
        """
        if len(self._known_threat_reputation_history) < 2:
            return False

        prev_round = self._engine.round - 1
        prev_rep = self._known_threat_reputation_history.get(prev_round, 0.0)
        current_rep = self._known_threat_reputation_history.get(self._engine.round, 0.0)

        rep_increase = current_rep - prev_rep

        if rep_increase > self._pivot_detection_threshold:
            logging.warning(f"[Honeypot] ⚠️ Previous threat reputation JUMPING: {prev_rep:.2f} → {current_rep:.2f} (+{rep_increase:.2f})")
            return True

        return False

    def _detect_reputation_crash(self, rep_table, reputation_system):
        """
        PUNTO CRÍTICO: Detecta un nodo que BAJÓ SU REPUTACIÓN BRUSCAMENTE.

        Patrón del atacante pivotado:
        1. Ronda N: Node_X aparece con reputación ALTA (> 0.7)
        2. Ronda N+1: Node_X reputación CALLA EN PICADA (caída > 0.4)
        3. Ronda N+1: Node_X es SILENCIOSO (no reporta)

        Criterios (TODOS):
        1. Tenía reputación ALTA en ronda anterior (> 0.7)
        2. Actual reputación BAJA mucho (caída > 0.4)
        3. Es SILENCIOSO (no reporta)
        4. NO es el nodo original (_known_threat_node)
        5. NO está en candidatos conocidos

        Retorna: dict con info del nodo sospechoso o None
        """
        crash_suspects = []

        # Necesitamos histórico (al menos 2 rondas)
        if self._engine.round < 1:
            return None

        for node_id, current_rep in rep_table.items():
            # Criterio 4: NO es el nodo original
            if node_id == self._known_threat_node:
                continue

            # Criterio 5: NO es candidato conocido
            if node_id in self._secondary_honeypot_candidates:
                continue

            # Obtener reputación anterior (si existe)
            prev_round = self._engine.round - 1
            if not hasattr(self, '_reputation_history'):
                self._reputation_history = {}

            if prev_round not in self._reputation_history:
                self._reputation_history[prev_round] = dict(rep_table)

            prev_rep = self._reputation_history.get(prev_round, {}).get(node_id, None)

            # Criterio 1 + 2: Había rep alta y ahora bajó mucho
            if prev_rep is None or prev_rep <= 0.7:
                continue

            drop = prev_rep - current_rep
            if drop < 0.4:  # No cayó lo suficiente
                continue

            # Criterio 3: Debe ser silencioso
            try:
                is_silent = not hasattr(reputation_system, "is_active_reporter") or \
                           not reputation_system.is_active_reporter(node_id)
            except:
                is_silent = True

            if not is_silent:
                continue

            # ✓ CUMPLE TODOS LOS CRITERIOS
            crash_suspects.append({
                "node": node_id,
                "prev_rep": prev_rep,
                "current_rep": current_rep,
                "drop": drop,
                "is_silent": is_silent,
                "confidence": drop * 100  # Qué tan brusca es la caída
            })

        # Registrar histórico para próxima ronda
        self._reputation_history[self._engine.round] = dict(rep_table)

        if not crash_suspects:
            logging.debug("[Honeypot] 🔍 No reputation crashes detected")
            return None

        # Ordenar por severidad de caída
        crash_suspects.sort(key=lambda x: x["drop"], reverse=True)

        top_suspect = crash_suspects[0]
        logging.critical(f"[Honeypot] 🚨 PRIMARY SIGNAL: REPUTATION CRASH DETECTED!")
        logging.critical(f"   Node: {top_suspect['node']}")
        logging.critical(f"   Previous Rep: {top_suspect['prev_rep']:.2f}")
        logging.critical(f"   Current Rep: {top_suspect['current_rep']:.2f}")
        logging.critical(f"   Drop: -{top_suspect['drop']:.2f}")
        logging.critical(f"   Silent: {top_suspect['is_silent']}")
        logging.critical(f"   Confidence: {top_suspect['confidence']:.1f}%")

        return top_suspect

    async def _spawn_secondary_honeypot_to_investigate(self, suspect_node):
        """
        Lanza una honeypot SECUNDARIA que irá a INVESTIGAR el nodo sospechoso.

        La honeypot secundaria:
        1. Se coloca en un nodo vecino honesto (como la original)
        2. Recibe el ID del sospechoso como "objetivo de investigación"
        3. Inyecta BAIT (como la original) y verifica si es REALMENTE malicioso
        4. Si confirma: contiene al atacante
        5. Si es falso positivo: descarta y sigue buscando
        """
        logging.info(f"[Honeypot] 🧬 Spawning SECONDARY HONEYPOT to INVESTIGATE {suspect_node}...")

        # 1. Obtener vecinos
        neighbors = await self._engine.cm.get_addrs_current_connections(only_direct=True, myself=False)
        if not neighbors:
            logging.warning(f"[Honeypot] No neighbors available to spawn secondary honeypot.")
            return

        # 2. Filtrar candidatos: buenos vecinos que no sean amenaza
        reputation_system = getattr(self._engine, "_reputation", None)
        rep_table = reputation_system.get_reputation_table() if reputation_system else {}

        candidates = []
        for neighbor in neighbors:
            rep = rep_table.get(neighbor, 0.5)
            # Buena reputación, no es nuestro nodo anterior, no es el sospechoso
            if (rep > 0.5 and
                neighbor != getattr(self, "previous_honeypot_node", None) and
                neighbor != self._known_threat_node and
                neighbor != suspect_node):  # El secundario NO se coloca al lado del sospechoso
                candidates.append((neighbor, rep))

        if not candidates:
            logging.warning(f"[Honeypot] No suitable candidates for secondary honeypot.")
            return

        # 3. Elegir candidato con mejor reputación
        candidates.sort(key=lambda x: x[1], reverse=True)
        target_node = candidates[0][0]

        logging.critical(f"[Honeypot] ✅ Selected node for SECONDARY HONEYPOT: {target_node}")
        logging.critical(f"   Reputation: {candidates[0][1]:.2f}")
        logging.critical(f"   Will INVESTIGATE suspect: {suspect_node}")
        logging.critical(f"   Mission: Verify threat and CONTAIN if real")

        # 4. Crear mensaje con la misión de investigación
        investigation_state = {
            "type": "secondary_honeypot_investigate",
            "source_honeypot": self._engine.addr,
            "suspect_node": suspect_node,  # Nodo a investigar
            "original_threat": self._known_threat_node,  # Para contexto
            "mission": "Verify if suspect is REAL attacker by injecting BAIT and checking models"
        }

        msg = self._engine.cm.create_message(
            "control",
            "role_transfer_request",
            log=json.dumps(investigation_state)
        )

        try:
            await self._engine.cm.send_message(target_node, msg)
            self._secondary_honeypot_candidates.add(suspect_node)
            logging.critical(f"[Honeypot] 📤 Investigation mission sent to {target_node}")
            logging.critical(f"   It will inject BAIT to {suspect_node}")
            logging.critical(f"   It will verify if models are TRULY malicious")
            logging.critical(f"   It will CONTAIN if confirmed, or REPORT if false positive")
        except Exception as e:
            logging.error(f"[Honeypot] Failed to send investigation mission to {target_node}: {e}")

    async def update_role_needed(self):
        """
        Check if self-decommission is requested or standard update needed.
        """
        if hasattr(self, "_decommission_requested") and self._decommission_requested:
             # Set the next role to AGGREGATOR internally if not already set
             async with self._next_role_locker:
                 self._next_role = Role.AGGREGATOR

        return await super().update_role_needed()
