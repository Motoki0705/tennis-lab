"""Rally simulator for BLCS - Multi-shot rally simulation.

Generates rally sequences by chaining multiple shots:
- Optional serve as first shot: a toss, then a launch solved for drawn speed and spin
- Return shots: volley (no bounce), normal (1st-2nd bounce), or late (2nd-3rd bounce)
- Rally termination on net hit, out-of-bounds, or max rallies
- No retry loop: each shot is simulated once with targeted velocity
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from src.tasks.blcs.generate_dataset.simulation.ball_physics import (
    BallPhysics,
    BallState,
    PhysicsConfig,
)
from src.tasks.blcs.generate_dataset.simulation.cell_manager import (
    NUM_CELLS_PER_SIDE,
    NUM_IN_COURT_CELLS,
    CellManager,
    ShotCategory,
)
from src.tasks.blcs.generate_dataset.simulation.net_contact import (
    NetContact,
    NetContactPlan,
    NetContactProposalRejected,
    sample_net_velocity,
    swept_net_contact,
)
from src.tasks.blcs.generate_dataset.simulation.targeted_velocity_sampler import (
    TargetedVelocityConfig,
    TargetedVelocitySampler,
)
from src.utils.schema.court import HALF_LENGTH

if TYPE_CHECKING:
    pass


class RallyEndReason(Enum):
    """Reason for rally termination."""

    ONGOING = "ongoing"
    NET_FAULT = "net_fault"
    DIRECT_FENCE = "direct_fence"
    OWN_SIDE_BOUNCE = "own_side_bounce"
    OUT = "out"
    MAX_RALLIES = "max_rallies"
    MAX_FRAMES = "max_frames"
    DOUBLE_BOUNCE = "double_bounce"


class ShotType(Enum):
    """Type of shot."""

    SERVE = "serve"
    GROUNDSTROKE = "groundstroke"
    VOLLEY = "volley"


@dataclass
class RallyConfig:
    """Configuration for rally simulation."""

    # Initial condition ranges
    z_range: tuple[float, float]
    spin_x_range: tuple[float, float]
    spin_y_range: tuple[float, float]
    spin_z_range: tuple[float, float]

    # Simulation parameters
    max_sim_frames: int
    output_fps: int
    sim_fps: int

    max_rallies: int
    max_total_frames: int
    hit_timing_range: tuple[float, float]
    return_z_range: tuple[float, float]

    # --- Serve ---
    serve_probability: float
    # Contact point (m): distance from the centre mark on the side facing the
    # service box diagonally, distance behind the baseline (negative: inside the
    # court) and height. The launch ranges belong to TargetedVelocityConfig.
    serve_contact_x_range: tuple[float, float]
    serve_contact_behind_baseline_range: tuple[float, float]
    serve_contact_z_range: tuple[float, float]
    toss_release_z_range: tuple[float, float]
    toss_vz_range: tuple[float, float]
    toss_xy_noise_range: tuple[float, float]
    toss_max_frames: int

    # --- Volley / multi-bounce ---
    volley_probability: float
    normal_return_probability: float
    late_return_probability: float

    # --- Target cell sampling ---
    # Probability of intentionally aiming at an out-court cell (rally-ending
    # fault). Directly controls the rally-length distribution: per-shot
    # continuation probability is roughly (1 - this value).
    out_court_target_probability: float


@dataclass
class ShotEventInfo:
    """Event information for a single shot within a rally."""

    shot_index: int
    from_side: str
    from_cell: int

    t_start: int
    t_net: int
    t_bounce1: int
    t_bounce2: int
    t_bounce3: int
    t_return: int

    bounce1_pos: Tensor | None
    bounce2_pos: Tensor | None
    bounce3_pos: Tensor | None

    category: ShotCategory
    to_cell: int
    shot_type: str  # ShotType.value
    return_type: str  # "volley" | "normal" | "late_return" | "none"


@dataclass(frozen=True)
class PhysicsEvent:
    """A discontinuous state change at simulation step ``step``.

    ``step`` indexes the rally's simulation samples; the sample at ``step`` holds
    the post-event state.  Kinds follow ``src.utils.physics.ball.EVENT_KINDS``.
    """

    kind: str
    step: int
    position: Tensor
    velocity_before: Tensor
    velocity_after: Tensor
    spin_before: Tensor
    spin_after: Tensor

    def shifted(self, offset: int) -> PhysicsEvent:
        return replace(self, step=self.step + offset)


@dataclass
class RallyResult:
    """Result of a rally simulation."""

    trajectory: Tensor
    velocities: Tensor
    trajectory_sim: Tensor

    shot_events: list[ShotEventInfo]

    rally_length: int
    end_reason: RallyEndReason
    total_frames: int
    winner_side: str | None

    initial_from_cell: int
    initial_from_side: str

    fps_out: int
    sim_fps: int
    # Every discontinuity of the concatenated simulation samples, in order.
    physics_events: list[PhysicsEvent]
    # Draws until the opening serve was legal (None: no opening serve).
    serve_draws: int | None = None


@dataclass
class ShotResult:
    """Result of a single-shot simulation."""

    trajectory: Tensor
    velocities: Tensor
    trajectory_sim: Tensor
    initial_state: BallState

    t_net: int
    t_fence: int
    t_bounce1: int
    t_bounce2: int

    net_pos: Tensor | None
    bounce1_pos: Tensor | None
    bounce2_pos: Tensor | None

    category: ShotCategory
    to_cell: int | None

    from_cell: int
    from_side: str
    target_side: str
    shot_type: ShotType


@dataclass
class InitialConditionResult:
    """Initial state and optional pre-shot trajectory (e.g., serve toss)."""

    initial_state: BallState
    pre_positions_sim: list[Tensor]
    pre_velocities_sim: list[Tensor]
    serve_target_cell: int | None = None
    serve_draws: int | None = None


class RallySimulator:
    """Simulates tennis rallies as sequences of shots.

    Key changes from previous version:
    - Supports serve as first shot (configurable probability)
    - Supports volley (no bounce) and late return (2nd-3rd bounce) with
      configurable probabilities
    - No retry loop: each shot computed once via targeted velocity
    - Shot type and return type recorded per shot
    """

    def __init__(
        self,
        *,
        physics_config: PhysicsConfig,
        rally_config: RallyConfig,
        cell_manager: CellManager,
        targeted_velocity_config: TargetedVelocityConfig,
        device: str | torch.device,
    ) -> None:
        """Initialize rally simulator.

        Args:
            physics_config: Physics parameters (already sampled for this rally).
            rally_config: Rally-specific parameters.
            cell_manager: Cell manager for position sampling.
            targeted_velocity_config: Configuration for targeted velocity sampling.
            device: Torch device.
        """
        self.physics = BallPhysics(physics_config)
        self.physics_config = physics_config
        self.rally_config = rally_config
        self.cell_manager = cell_manager
        self.device = torch.device(device)

        self.targeted_velocity_sampler = TargetedVelocitySampler(
            cell_manager=self.cell_manager,
            config=targeted_velocity_config,
            device=device,
        )

    def sample_initial_condition(
        self,
        from_cell: int,
        from_side: str,
        shot_type: ShotType = ShotType.GROUNDSTROKE,
        *,
        net_contact: NetContact | None = None,
    ) -> InitialConditionResult:
        """Sample initial conditions for a shot."""
        cfg = self.rally_config
        if shot_type == ShotType.SERVE:
            return self._sample_serve_with_toss(from_side)

        position = self.cell_manager.sample_position_in_cell(
            cell_id=from_cell,
            side=from_side,
            z_range=cfg.z_range,
            device=self.device,
        )
        target_cell = self._sample_target_cell()
        initial_state = self._sample_return_initial_state(
            ball_pos_at_return=position,
            from_side=from_side,
            target_cell=target_cell,
            net_contact=net_contact,
        )
        return InitialConditionResult(
            initial_state=initial_state,
            pre_positions_sim=[],
            pre_velocities_sim=[],
        )

    @staticmethod
    def _uniform(bounds: tuple[float, float]) -> float:
        low, high = bounds
        return float(low + torch.rand(1).item() * (high - low))

    def _sample_serve_contact_xy(self, from_side: str, target_cell: int) -> Tensor:
        """Sample where the serve is struck, diagonally opposite its service box."""
        cfg = self.rally_config
        target_side = "far" if from_side == "near" else "near"
        box = self.cell_manager.cell_id_to_bounds(target_cell, target_side)
        away_from_box = -1.0 if box.x_min + box.x_max > 0 else 1.0
        x = away_from_box * self._uniform(cfg.serve_contact_x_range)
        y = HALF_LENGTH + self._uniform(cfg.serve_contact_behind_baseline_range)
        return torch.tensor([x, y if from_side == "far" else -y], device=self.device)

    def _sample_serve_target_cell(self) -> int:
        """Sample target service box cell ID (0: deuce, 1: ad)."""
        return 0 if torch.rand(1).item() < 0.5 else 1

    def _simulate_toss_until_contact(
        self, contact_xy: Tensor
    ) -> tuple[list[Tensor], list[Tensor]]:
        """Simulate a toss up to the racket contact, which is its last sample.

        The contact is drawn among the samples of the descent whose height lies
        in ``serve_contact_z_range``. The toss is flown once to learn how far it
        drifts and again from the release point that brings it to ``contact_xy``.
        """
        cfg = self.rally_config
        low, high = cfg.serve_contact_z_range
        release_z = self._uniform(cfg.toss_release_z_range)
        velocity = torch.tensor(
            [
                self._uniform(cfg.toss_xy_noise_range),
                self._uniform(cfg.toss_xy_noise_range),
                self._uniform(cfg.toss_vz_range),
            ],
            device=self.device,
        )

        def fly(release_xy: Tensor) -> list[BallState]:
            release = torch.cat([release_xy, release_xy.new_tensor([release_z])])
            states = [BallState(release, velocity, torch.zeros_like(velocity))]
            while len(states) < cfg.toss_max_frames:
                state = self.physics.step(states[-1])
                if state.velocity[2] < 0 and state.position[2] < low:
                    return states
                states.append(state)
            raise RuntimeError(
                f"The serve toss did not fall below {low} m within "
                f"toss_max_frames={cfg.toss_max_frames}: release_z={release_z}, "
                f"velocity={velocity.tolist()}."
            )

        toss = fly(torch.zeros_like(contact_xy))
        contacts = [
            index
            for index, state in enumerate(toss)
            if state.velocity[2] < 0 and state.position[2] <= high
        ]
        if not contacts:
            raise RuntimeError(
                f"The serve toss never falls through {low}-{high} m: "
                f"release_z={release_z}, velocity={velocity.tolist()}."
            )
        contact = contacts[int(torch.randint(len(contacts), (1,)).item())]
        toss = fly(contact_xy - toss[contact].position[:2])[: contact + 1]
        return [state.position for state in toss], [state.velocity for state in toss]

    def _sample_serve_with_toss(self, from_side: str) -> InitialConditionResult:
        """Sample serve by generating toss first, then serve initial state."""
        target_side = "far" if from_side == "near" else "near"
        target_cell = self._sample_serve_target_cell()
        toss_positions, toss_velocities = self._simulate_toss_until_contact(
            self._sample_serve_contact_xy(from_side, target_cell)
        )
        contact_pos = toss_positions[-1].clone()
        serve = self.targeted_velocity_sampler.sample_serve(
            start_pos=contact_pos,
            target_cell=target_cell,
            target_side=target_side,
            physics=self.physics,
        )
        return InitialConditionResult(
            initial_state=BallState(
                position=contact_pos, velocity=serve.velocity, spin=serve.spin
            ),
            pre_positions_sim=toss_positions,
            pre_velocities_sim=toss_velocities,
            serve_target_cell=target_cell,
            serve_draws=serve.draws,
        )

    def _sample_spin(self) -> Tensor:
        """Sample spin angular velocity in rad/s."""
        cfg = self.rally_config
        spin_x = cfg.spin_x_range[0] + torch.rand(1).item() * (
            cfg.spin_x_range[1] - cfg.spin_x_range[0]
        )
        spin_y = cfg.spin_y_range[0] + torch.rand(1).item() * (
            cfg.spin_y_range[1] - cfg.spin_y_range[0]
        )
        spin_z = cfg.spin_z_range[0] + torch.rand(1).item() * (
            cfg.spin_z_range[1] - cfg.spin_z_range[0]
        )
        return torch.tensor([spin_x, spin_y, spin_z], device=self.device)

    def simulate_shot(
        self,
        initial_state: BallState,
        from_cell: int,
        from_side: str,
        shot_type: ShotType = ShotType.GROUNDSTROKE,
    ) -> ShotResult:
        """Simulate a single shot until second bounce/fence/max frames."""
        cfg = self.rally_config
        target_side = "far" if from_side == "near" else "near"

        state = initial_state.clone()
        trajectory_sim: list[Tensor] = [state.position.clone()]
        velocities_sim: list[Tensor] = [state.velocity.clone()]

        bounce_count = 0
        t_net_sim = -1
        t_fence_sim = -1
        t_bounce1_sim = -1
        t_bounce2_sim = -1
        net_pos: Tensor | None = None
        bounce1_pos: Tensor | None = None
        bounce2_pos: Tensor | None = None
        hit_net_before_bounce = False
        hit_fence_before_bounce = False

        for frame in range(cfg.max_sim_frames - 1):
            prev_pos = state.position.clone()
            state = self.physics.step(state)

            if bounce_count == 0 and t_net_sim < 0:
                hit_net, pos_at_net = self.physics.check_net_collision(
                    prev_pos, state.position
                )
                if hit_net:
                    t_net_sim = frame + 1
                    net_pos = pos_at_net
                    hit_net_before_bounce = True
                    state = self.physics.apply_net_collision(state, net_pos=pos_at_net)
                hit_fence, pos_at_fence, fence_normal = (
                    self.physics.check_fence_collision(prev_pos, state.position)
                )
                if hit_fence and pos_at_fence is not None and fence_normal is not None:
                    hit_fence_before_bounce = True
                    t_fence_sim = frame + 1
                    state = self.physics.apply_fence_collision(
                        state,
                        fence_pos=pos_at_fence,
                        fence_normal=fence_normal,
                    )

            state, bounced = self.physics.handle_bounce(state)
            if bounced:
                bounce_count += 1
                if bounce_count == 1:
                    t_bounce1_sim = frame + 1
                    bounce1_pos = state.position.clone()
                elif bounce_count == 2:
                    t_bounce2_sim = frame + 1
                    bounce2_pos = state.position.clone()
                    trajectory_sim.append(state.position.clone())
                    velocities_sim.append(state.velocity.clone())
                    break

            trajectory_sim.append(state.position.clone())
            velocities_sim.append(state.velocity.clone())

        trajectory_sim_tensor = torch.stack(trajectory_sim, dim=0)
        velocities_sim_tensor = torch.stack(velocities_sim, dim=0)
        downsample_factor = cfg.sim_fps // cfg.output_fps
        trajectory = trajectory_sim_tensor[::downsample_factor]
        velocities = velocities_sim_tensor[::downsample_factor]

        def convert_time(t_sim: int) -> int:
            return -1 if t_sim < 0 else t_sim // downsample_factor

        category, to_cell = self.cell_manager.classify_shot(
            hit_net_before_bounce=hit_net_before_bounce,
            hit_fence_before_bounce=hit_fence_before_bounce,
            bounce_pos=bounce1_pos,
            target_side=target_side,
        )

        return ShotResult(
            trajectory=trajectory,
            velocities=velocities,
            trajectory_sim=trajectory_sim_tensor,
            initial_state=initial_state,
            t_net=convert_time(t_net_sim),
            t_fence=convert_time(t_fence_sim),
            t_bounce1=convert_time(t_bounce1_sim),
            t_bounce2=convert_time(t_bounce2_sim),
            net_pos=net_pos,
            bounce1_pos=bounce1_pos,
            bounce2_pos=bounce2_pos,
            category=category,
            to_cell=to_cell,
            from_cell=from_cell,
            from_side=from_side,
            target_side=target_side,
            shot_type=shot_type,
        )

    # ------------------------------------------------------------------
    # Rally end detection
    # ------------------------------------------------------------------

    def check_rally_end(
        self,
        bounce_pos: Tensor | None,
        hit_net_before_bounce: bool,
        hit_fence_before_bounce: bool,
        target_side: str,
    ) -> tuple[bool, RallyEndReason]:
        """Check if rally should end based on current shot result."""
        if hit_fence_before_bounce:
            return True, RallyEndReason.DIRECT_FENCE

        if bounce_pos is None:
            return True, RallyEndReason.NET_FAULT

        if not self.cell_manager.is_position_on_side(bounce_pos, target_side):
            if hit_net_before_bounce:
                return True, RallyEndReason.NET_FAULT
            return True, RallyEndReason.OWN_SIDE_BOUNCE

        to_cell = self.cell_manager.position_to_cell_id(bounce_pos, target_side)
        if not self.cell_manager.is_in_court(to_cell):
            return True, RallyEndReason.OUT

        return False, RallyEndReason.ONGOING

    # ------------------------------------------------------------------
    # Return type sampling
    # ------------------------------------------------------------------

    def _decide_return_type(self) -> str:
        """Decide how the opponent returns the ball.

        Uses normalized probabilities so the three config values can be
        specified independently without requiring their sum to be 1.0.
        """
        cfg = self.rally_config
        p_volley = max(0.0, float(cfg.volley_probability))
        p_normal = max(0.0, float(cfg.normal_return_probability))
        p_late = max(0.0, float(cfg.late_return_probability))
        total = p_volley + p_normal + p_late

        if total <= 0.0:
            return "normal"

        r = torch.rand(1).item() * total
        if r < p_volley:
            return "volley"
        if r < p_volley + p_normal:
            return "normal"
        return "late_return"

    # ------------------------------------------------------------------
    # Return timing
    # ------------------------------------------------------------------

    def _sample_return_timing(
        self,
        return_type: str,
        target_side: str,
        t_net_sim: int,
        t_bounce1_sim: int,
        t_bounce2_sim: int,
        t_bounce3_sim: int,
        trajectory_sim: list[Tensor],
    ) -> int:
        """Sample frame for return hit based on return_type.

        Args:
            return_type: "volley", "normal", or "late_return".
            target_side: Canonical side occupied by the returning player.
            t_net_sim: Frame when ball crosses net.
            t_bounce1_sim: First bounce frame.
            t_bounce2_sim: Second bounce frame.
            t_bounce3_sim: Third bounce frame.
            trajectory_sim: Full-res trajectory.

        Returns:
            Frame index for return hit (sim fps).

        A requested late return without a recorded second bounce uses the
        bounded post-first-bounce timing window defined for that case.
        """
        cfg = self.rally_config
        max_idx = len(trajectory_sim) - 1
        if max_idx <= 0:
            return 0

        if return_type == "volley":
            # Return between net crossing and first bounce (or end)
            start = max(0, t_net_sim + 1)
            end = t_bounce1_sim if t_bounce1_sim >= 0 else max_idx
            end = min(end - 1, max_idx)  # before bounce
            if start > end:
                start = max(0, t_net_sim)
                end = max(start, max_idx)
        elif return_type == "late_return":
            # Return between 2nd and 3rd bounce
            if t_bounce2_sim >= 0:
                start = t_bounce2_sim
                end = (
                    t_bounce3_sim
                    if t_bounce3_sim >= 0
                    else min(t_bounce2_sim + cfg.sim_fps, max_idx)
                )
            else:
                # Explicit late-return contract when a second bounce is absent.
                start = max(0, t_bounce1_sim)
                estimated_b2 = (
                    t_bounce1_sim + cfg.sim_fps if t_bounce1_sim >= 0 else max_idx
                )
                end = min(estimated_b2, max_idx)
        else:  # normal
            start = max(0, t_bounce1_sim)
            end = (
                t_bounce2_sim
                if t_bounce2_sim >= 0
                else min(start + cfg.sim_fps, max_idx)
            )

        end = min(end, max_idx)
        if start > end:
            return min(start, max_idx)

        # Sample timing within range.  A return belongs to the receiving player
        # only after the ball is inside that player's bounded canonical half.
        # This is an exact geometry predicate, not a side tolerance.
        side_candidates = [
            i
            for i in range(start, min(end + 1, max_idx + 1))
            if self.cell_manager.is_position_in_cell_grid(
                trajectory_sim[i], target_side
            )
        ]
        if not side_candidates:
            raise RuntimeError(
                "Full-physics targeted-velocity refinement produced no valid landing "
                "return window on the requested canonical court side."
            )

        min_frac, max_frac = cfg.hit_timing_range
        frac = min_frac + torch.rand(1).item() * (max_frac - min_frac)
        t_return = int(start + frac * (end - start))

        # Prefer z within return_z_range
        z_min, z_max = cfg.return_z_range
        candidates = []
        for i in side_candidates:
            z_val = float(trajectory_sim[i][2].item())
            if z_min <= z_val <= z_max:
                candidates.append(i)
        eligible = candidates if candidates else side_candidates
        t_return = min(eligible, key=lambda i: abs(i - t_return))

        return min(t_return, max_idx)

    # ------------------------------------------------------------------
    # Return shot generation
    # ------------------------------------------------------------------

    def _sample_return_initial_state(
        self,
        ball_pos_at_return: Tensor,
        from_side: str,
        target_cell: int,
        *,
        net_contact: NetContact | None = None,
    ) -> BallState:
        """Sample initial state for return shot (single attempt, no retry)."""
        target_side = "far" if from_side == "near" else "near"

        if not self.cell_manager.is_position_in_cell_grid(
            ball_pos_at_return, from_side
        ):
            raise RuntimeError(
                "Full-physics targeted-velocity refinement produced no valid landing "
                "return position on the requested canonical court side."
            )

        position = ball_pos_at_return.clone()
        spin = self._sample_spin()
        if net_contact is not None:
            return BallState(
                position,
                sample_net_velocity(position, spin, self.physics, net_contact),
                spin,
            )

        velocity = self.targeted_velocity_sampler.sample_velocity_for_target_cell(
            start_pos=position,
            target_cell=target_cell,
            target_side=target_side,
            from_side=from_side,
            physics=self.physics,
            spin=spin,
        )

        return BallState(position=position, velocity=velocity, spin=spin)

    def _sample_target_cell(self) -> int:
        """Sample a target cell for the next shot.

        Returns a random in-court cell with bias toward service boxes and
        back court, with small probability of out-court targeting.
        """
        p_out = max(
            0.0, min(1.0, float(self.rally_config.out_court_target_probability))
        )
        r = torch.rand(1).item()
        if r >= p_out:
            # In-court (0-5)
            return int(torch.randint(0, NUM_IN_COURT_CELLS, (1,)).item())
        else:
            # Out-court (6-8) — intentional faults for variation
            return int(
                NUM_IN_COURT_CELLS
                + torch.randint(0, NUM_CELLS_PER_SIDE - NUM_IN_COURT_CELLS, (1,)).item()
            )

    # ------------------------------------------------------------------
    # Single shot simulation (extended for 3 bounces)
    # ------------------------------------------------------------------

    def _simulate_single_shot(
        self,
        initial_state: BallState,
        from_cell: int,
        from_side: str,
        max_frames: int,
        max_bounces: int = 3,
        *,
        swept_net: bool = False,
    ) -> dict:
        """Simulate a single shot within a rally.

        Extended to track up to 3 bounces for late-return support.
        """
        cfg = self.rally_config
        target_side = "far" if from_side == "near" else "near"

        state = initial_state.clone()
        trajectory_sim: list[Tensor] = [state.position.clone()]
        velocities_sim: list[Tensor] = [state.velocity.clone()]

        bounce_count = 0
        t_net_sim = -1
        t_bounce1_sim = -1
        t_bounce2_sim = -1
        t_bounce3_sim = -1
        bounce1_pos: Tensor | None = None
        bounce2_pos: Tensor | None = None
        bounce3_pos: Tensor | None = None
        hit_net_before_bounce = False
        hit_fence_before_bounce = False

        actual_max_frames = min(cfg.max_sim_frames, max_frames)
        events: list[PhysicsEvent] = []

        def record(kind: str, step: int, before: BallState, after: BallState) -> None:
            events.append(
                PhysicsEvent(
                    kind=kind,
                    step=step,
                    position=after.position.clone(),
                    velocity_before=before.velocity.clone(),
                    velocity_after=after.velocity.clone(),
                    spin_before=before.spin.clone(),
                    spin_after=after.spin.clone(),
                )
            )

        for frame in range(actual_max_frames - 1):
            prev_pos = state.position.clone()

            state = self.physics.step(state)

            # Check net collision
            if bounce_count == 0 and t_net_sim < 0:
                if swept_net:
                    pos_at_net = swept_net_contact(
                        prev_pos, state.position, self.physics
                    )
                    hit_net = pos_at_net is not None
                else:
                    hit_net, pos_at_net = self.physics.check_net_collision(
                        prev_pos, state.position
                    )
                if hit_net:
                    t_net_sim = frame + 1
                    hit_net_before_bounce = True
                    before = state
                    state = self.physics.apply_net_collision(state, net_pos=pos_at_net)
                    record("net", frame + 1, before, state)
                hit_fence, pos_at_fence, fence_normal = (
                    self.physics.check_fence_collision(prev_pos, state.position)
                )
                if hit_fence and pos_at_fence is not None and fence_normal is not None:
                    hit_fence_before_bounce = True
                    before = state
                    state = self.physics.apply_fence_collision(
                        state,
                        fence_pos=pos_at_fence,
                        fence_normal=fence_normal,
                    )
                    record("fence", frame + 1, before, state)

            # Record net crossing (even when ball clears net)
            if t_net_sim < 0 and bounce_count == 0:
                cleared = self.physics.compute_net_clearance(prev_pos, state.position)
                if cleared is not None and cleared >= 0:
                    t_net_sim = frame + 1

            # Handle bounce
            before = state
            state, bounced = self.physics.handle_bounce(state)
            if bounced:
                record("bounce", frame + 1, before, state)
                bounce_count += 1
                if bounce_count == 1:
                    t_bounce1_sim = frame + 1
                    bounce1_pos = state.position.clone()
                elif bounce_count == 2:
                    t_bounce2_sim = frame + 1
                    bounce2_pos = state.position.clone()
                elif bounce_count == 3:
                    t_bounce3_sim = frame + 1
                    bounce3_pos = state.position.clone()
                    trajectory_sim.append(state.position.clone())
                    velocities_sim.append(state.velocity.clone())
                    break

            trajectory_sim.append(state.position.clone())
            velocities_sim.append(state.velocity.clone())

        if swept_net and not hit_net_before_bounce:
            raise NetContactProposalRejected("The aimed shot missed the net")
        if (
            swept_net
            and bounce1_pos is not None
            and self.cell_manager.is_position_on_side(bounce1_pos, target_side)
            and not self.cell_manager.is_position_in_cell_grid(bounce1_pos, target_side)
        ):
            raise NetContactProposalRejected(
                "The aimed shot landed beyond the receiving half-court grid"
            )

        category, to_cell = self.cell_manager.classify_shot(
            hit_net_before_bounce=hit_net_before_bounce,
            hit_fence_before_bounce=hit_fence_before_bounce,
            bounce_pos=bounce1_pos,
            target_side=target_side,
        )

        return {
            "trajectory_sim": trajectory_sim,
            "velocities_sim": velocities_sim,
            "t_net_sim": t_net_sim,
            "t_bounce1_sim": t_bounce1_sim,
            "t_bounce2_sim": t_bounce2_sim,
            "t_bounce3_sim": t_bounce3_sim,
            "bounce1_pos": bounce1_pos,
            "bounce2_pos": bounce2_pos,
            "bounce3_pos": bounce3_pos,
            "hit_net_before_bounce": hit_net_before_bounce,
            "hit_fence_before_bounce": hit_fence_before_bounce,
            "category": category,
            "to_cell": to_cell,
            "events": events,
        }

    # ------------------------------------------------------------------
    # Main rally loop
    # ------------------------------------------------------------------

    def simulate_rally(
        self,
        from_cell: int,
        from_side: str,
        *,
        net_plan: NetContactPlan | None = None,
    ) -> RallyResult:
        """Simulate a complete rally.

        Key design decisions:
        - First shot may be a serve (configurable probability)
        - Non-serve first shot uses targeted-cell sampling
        - Each return is a single targeted-velocity attempt (no retry loop)
        - Return type (volley/normal/late_return) sampled per return
        - Shot always accepted regardless of landing cell
        """
        cfg = self.rally_config
        if net_plan is not None:
            max_index = cfg.max_rallies - 1 - (net_plan.outcome is NetContact.CROSSED)
            if not 0 <= net_plan.shot_index <= max_index:
                raise ValueError(
                    "Net contact needs a valid shot index and room for a return when crossed"
                )

        def contact_at(index: int) -> NetContact | None:
            if net_plan is not None and index == net_plan.shot_index:
                return net_plan.outcome
            return None

        all_positions_sim: list[Tensor] = []
        all_velocities_sim: list[Tensor] = []
        shot_events: list[ShotEventInfo] = []

        current_side = from_side
        current_cell = from_cell
        total_sim_frames = 0
        rally_count = 0
        physics_events: list[PhysicsEvent] = []
        # Ball state just before the next racket hit (None: no incoming ball).
        state_before_hit: BallState | None = None
        end_reason = RallyEndReason.ONGOING
        winner_side: str | None = None
        serve_draws: int | None = None

        # Decide if first shot is a serve
        is_serve = (
            torch.rand(1).item() < cfg.serve_probability and contact_at(0) is None
        )
        first_shot_type = ShotType.SERVE if is_serve else ShotType.GROUNDSTROKE

        while rally_count < cfg.max_rallies:
            target_side = "far" if current_side == "near" else "near"

            # --- Generate shot ---
            if rally_count == 0:
                # First shot
                shot_type = first_shot_type
                if shot_type == ShotType.SERVE:
                    # Serve: start from behind baseline, target service box
                    init_result = self.sample_initial_condition(
                        from_cell=current_cell,
                        from_side=current_side,
                        shot_type=ShotType.SERVE,
                    )
                    serve_draws = init_result.serve_draws
                    toss = BallState(
                        position=init_result.pre_positions_sim[0],
                        velocity=init_result.pre_velocities_sim[0],
                        spin=torch.zeros(3, device=self.device),
                    )
                    physics_events.append(
                        PhysicsEvent(
                            kind="toss",
                            step=0,
                            position=toss.position.clone(),
                            velocity_before=toss.velocity.clone(),
                            velocity_after=toss.velocity.clone(),
                            spin_before=toss.spin.clone(),
                            spin_after=toss.spin.clone(),
                        )
                    )
                    state_before_hit = BallState(
                        position=init_result.pre_positions_sim[-1],
                        velocity=init_result.pre_velocities_sim[-1],
                        spin=toss.spin,
                    )
                    if len(init_result.pre_positions_sim) > 1:
                        all_positions_sim.extend(init_result.pre_positions_sim[:-1])
                        all_velocities_sim.extend(init_result.pre_velocities_sim[:-1])
                        total_sim_frames += len(init_result.pre_positions_sim) - 1
                        if total_sim_frames >= cfg.max_total_frames:
                            end_reason = RallyEndReason.MAX_FRAMES
                            break
                    initial_state = init_result.initial_state
                else:
                    init_result = self.sample_initial_condition(
                        from_cell=current_cell,
                        from_side=current_side,
                        shot_type=ShotType.GROUNDSTROKE,
                        net_contact=contact_at(0),
                    )
                    initial_state = init_result.initial_state
            else:
                shot_type = ShotType.GROUNDSTROKE

            shot_result = self._simulate_single_shot(
                initial_state=initial_state,
                from_cell=current_cell,
                from_side=current_side,
                max_frames=cfg.max_total_frames - total_sim_frames,
                max_bounces=3,
                swept_net=contact_at(rally_count) is not None,
            )

            # --- Decide return type ---
            if rally_count < cfg.max_rallies - 1:
                return_type = self._decide_return_type()
            else:
                return_type = "none"

            # --- Calculate frame offsets ---
            t_offset = len(all_positions_sim)
            downsample = cfg.sim_fps // cfg.output_fps
            before_hit = state_before_hit or initial_state
            physics_events.append(
                PhysicsEvent(
                    kind="shot",
                    step=t_offset,
                    position=initial_state.position.clone(),
                    velocity_before=before_hit.velocity.clone(),
                    velocity_after=initial_state.velocity.clone(),
                    spin_before=before_hit.spin.clone(),
                    spin_after=initial_state.spin.clone(),
                )
            )
            shot_physics_events: list[PhysicsEvent] = shot_result["events"]
            match shot_result["to_cell"]:
                case int() as event_to_cell:
                    pass
                case None:
                    event_to_cell = -1
                case unexpected_to_cell:
                    raise TypeError(
                        "Shot classification must provide an integer cell or None, "
                        f"got {unexpected_to_cell!r}."
                    )

            shot_info = ShotEventInfo(
                shot_index=rally_count,
                from_side=current_side,
                from_cell=current_cell,
                t_start=t_offset // downsample,
                t_net=self._convert_time(
                    shot_result["t_net_sim"], downsample, t_offset
                ),
                t_bounce1=self._convert_time(
                    shot_result["t_bounce1_sim"], downsample, t_offset
                ),
                t_bounce2=self._convert_time(
                    shot_result["t_bounce2_sim"], downsample, t_offset
                ),
                t_bounce3=self._convert_time(
                    shot_result["t_bounce3_sim"], downsample, t_offset
                ),
                t_return=-1,
                bounce1_pos=shot_result["bounce1_pos"],
                bounce2_pos=shot_result["bounce2_pos"],
                bounce3_pos=shot_result["bounce3_pos"],
                category=shot_result["category"],
                to_cell=event_to_cell,
                shot_type=shot_type.value,
                return_type=return_type,
            )

            # --- Check rally termination ---
            should_end, reason = self.check_rally_end(
                bounce_pos=shot_result["bounce1_pos"],
                hit_net_before_bounce=shot_result["hit_net_before_bounce"],
                hit_fence_before_bounce=shot_result["hit_fence_before_bounce"],
                target_side=target_side,
            )

            if should_end:
                physics_events.extend(e.shifted(t_offset) for e in shot_physics_events)
                all_positions_sim.extend(shot_result["trajectory_sim"])
                all_velocities_sim.extend(shot_result["velocities_sim"])
                total_sim_frames += len(shot_result["trajectory_sim"])
                end_reason = reason
                winner_side = target_side
                shot_events.append(shot_info)
                break

            # --- Sample return timing ---
            t_return_sim = self._sample_return_timing(
                return_type=return_type,
                target_side=target_side,
                t_net_sim=shot_result["t_net_sim"],
                t_bounce1_sim=shot_result["t_bounce1_sim"],
                t_bounce2_sim=shot_result["t_bounce2_sim"],
                t_bounce3_sim=shot_result["t_bounce3_sim"],
                trajectory_sim=shot_result["trajectory_sim"],
            )

            # Check double/triple bounce before return
            if (
                return_type == "normal"
                and shot_result["t_bounce2_sim"] >= 0
                and shot_result["t_bounce2_sim"] <= t_return_sim
            ):
                physics_events.extend(e.shifted(t_offset) for e in shot_physics_events)
                all_positions_sim.extend(shot_result["trajectory_sim"])
                all_velocities_sim.extend(shot_result["velocities_sim"])
                total_sim_frames += len(shot_result["trajectory_sim"])
                end_reason = RallyEndReason.DOUBLE_BOUNCE
                winner_side = current_side
                shot_events.append(shot_info)
                break

            t_return_sim = min(t_return_sim, len(shot_result["trajectory_sim"]) - 1)

            ball_pos_at_return = shot_result["trajectory_sim"][t_return_sim]

            # The hit sample opens the next shot, which starts from this position;
            # appending it here too would stall the ball for one simulation step.
            trajectory_to_add = shot_result["trajectory_sim"][:t_return_sim]
            velocities_to_add = shot_result["velocities_sim"][:t_return_sim]
            kept_events = [e for e in shot_physics_events if e.step < t_return_sim]
            physics_events.extend(e.shifted(t_offset) for e in kept_events)
            state_before_hit = BallState(
                position=ball_pos_at_return,
                velocity=shot_result["velocities_sim"][t_return_sim],
                spin=kept_events[-1].spin_after if kept_events else initial_state.spin,
            )
            all_positions_sim.extend(trajectory_to_add)
            all_velocities_sim.extend(velocities_to_add)
            total_sim_frames += len(trajectory_to_add)

            if total_sim_frames >= cfg.max_total_frames:
                end_reason = RallyEndReason.MAX_FRAMES
                shot_events.append(shot_info)
                break

            shot_info.t_return = self._convert_time(t_return_sim, downsample, t_offset)
            shot_events.append(shot_info)

            # --- Setup next shot ---
            rally_count += 1
            current_side = target_side
            current_cell = self.cell_manager.position_to_cell_id(
                ball_pos_at_return, target_side
            )

            # Sample target and initial state for next shot (no retry)
            target_cell = self._sample_target_cell()

            # For volley, the shot type is VOLLEY
            if return_type == "volley":
                shot_type = ShotType.VOLLEY
            else:
                shot_type = ShotType.GROUNDSTROKE

            initial_state = self._sample_return_initial_state(
                ball_pos_at_return=ball_pos_at_return,
                from_side=current_side,
                target_cell=target_cell,
                net_contact=contact_at(rally_count),
            )

        if end_reason == RallyEndReason.ONGOING:
            end_reason = RallyEndReason.MAX_RALLIES

        if len(all_positions_sim) == 0:
            return RallyResult(
                trajectory=torch.zeros(1, 3),
                velocities=torch.zeros(1, 3),
                trajectory_sim=torch.zeros(1, 3),
                shot_events=[],
                rally_length=0,
                end_reason=end_reason,
                total_frames=0,
                winner_side=winner_side,
                initial_from_cell=from_cell,
                initial_from_side=from_side,
                fps_out=cfg.output_fps,
                sim_fps=cfg.sim_fps,
                physics_events=physics_events,
                serve_draws=serve_draws,
            )

        trajectory_sim = torch.stack(all_positions_sim, dim=0)
        velocities_sim = torch.stack(all_velocities_sim, dim=0)

        downsample = cfg.sim_fps // cfg.output_fps
        trajectory = trajectory_sim[::downsample]
        velocities = velocities_sim[::downsample]

        return RallyResult(
            trajectory=trajectory,
            velocities=velocities,
            trajectory_sim=trajectory_sim,
            shot_events=shot_events,
            rally_length=len(shot_events),
            end_reason=end_reason,
            total_frames=len(trajectory),
            winner_side=winner_side,
            initial_from_cell=from_cell,
            initial_from_side=from_side,
            fps_out=cfg.output_fps,
            sim_fps=cfg.sim_fps,
            physics_events=physics_events,
            serve_draws=serve_draws,
        )

    def _convert_time(self, t_sim: int, downsample: int, offset: int) -> int:
        """Convert simulation frame to output frame with offset."""
        if t_sim < 0:
            return -1
        return (offset + t_sim) // downsample

    def generate_rally(
        self, from_cell: int, from_side: str, *, net_plan: NetContactPlan | None = None
    ) -> RallyResult:
        """Generate a complete rally from sampling to simulation."""
        return self.simulate_rally(from_cell, from_side, net_plan=net_plan)
