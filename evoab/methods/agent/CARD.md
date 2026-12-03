# Agent (Unified Tool Architecture)

EvoAB's single built-in method where every robot interaction paradigm is expressed as a composable tool:

- **Motion & Direct Control (`gripper`)**: `move` (goal-directed pose/gripper/hold motion) and `move_chunk` (direct row-by-row action chunks in `abs_eef`, `delta_eef`, or `joint_abs`). Turning off all other tools and leaving only `move_chunk` (or `move`) produces pure Direct Control inside the same agent loop.
- **Continuous Code (`code`)**: `write_code` (create/append/edit files continuously in one episode workspace) and `run_code` (persistent Python session connected to the episode's robot API).
- **Scene Perception (`scene`)**: `capture_scene`, `view_env_state`, `locate`, and `get_robot_status`.
- **Skills (`skills`)** and **Episode (`episode`)**: `list_skills`, `read_skill`, and `finish`.

Narrow tools through `--set` overrides, recipe files, or Studio's unified Tool Picker.
