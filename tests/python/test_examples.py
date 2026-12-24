"""Fast smoke tests for Phase 4 example scripts and custom PPO CNN extractor."""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from aero_rl import AirfoilParams

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _ensure_examples_on_path() -> None:
    examples_str = str(EXAMPLES_DIR)
    if examples_str not in sys.path:
        sys.path.insert(0, examples_str)


def test_steady_airfoil_verification_smoke() -> None:
    _ensure_examples_on_path()
    from _eval_utils import evaluate_airfoil_steady

    metrics = evaluate_airfoil_steady(
        AirfoilParams(m=0.0, p=0.4, t=0.12, alpha_deg=0.0),
        nx=64,
        ny=32,
        chord=12.0,
        total_steps=160,
        avg_window=60,
        render_frame=False,
    )
    assert not metrics.diverged
    assert metrics.cd > 0.0
    assert abs(metrics.cl) < 0.05


def test_cem_demo_smoke_exports_png_and_gif(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_optimize_airfoil

    baseline, optimized, png_path, gif_path = demo_optimize_airfoil.run_demo(
        objective="lift_to_drag",
        seed=7,
        out_dir=tmp_path,
        n_iters=2,
        pop_size=3,
        elite_k=2,
        nx=64,
        ny=32,
        chord=12.0,
        warmup_steps=25,
        n_substeps=20,
        force_avg_window=10,
        max_steps=3,
        eval_steps=80,
        eval_avg_window=30,
    )
    assert not baseline.diverged and not optimized.diverged
    assert png_path.exists() and png_path.stat().st_size > 0
    assert gif_path.exists() and gif_path.stat().st_size > 0


def test_flow_params_extractor_multi_resolution() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    _ensure_examples_on_path()
    from train_ppo import FlowParamsExtractor

    for ny, nx in ((64, 160), (32, 80)):
        obs_space = gym.spaces.Dict(
            {
                "flow": gym.spaces.Box(-10.0, 10.0, shape=(4, ny, nx), dtype=np.float32),
                "params": gym.spaces.Box(
                    low=np.array([0.0, 0.2, 0.08, -15.0], dtype=np.float32),
                    high=np.array([0.08, 0.6, 0.24, 15.0], dtype=np.float32),
                    dtype=np.float32,
                ),
            }
        )
        extractor = FlowParamsExtractor(obs_space, features_dim=96)
        batch = {
            "flow": torch.zeros((2, 4, ny, nx), dtype=torch.float32),
            "params": torch.tensor(
                [[0.02, 0.4, 0.12, 4.0], [0.06, 0.3, 0.10, 10.0]], dtype=torch.float32
            ),
        }
        out = extractor(batch)
        assert out.shape == (2, 96)
        assert torch.all(torch.isfinite(out))
        out.sum().backward()


def test_wake_control_demo_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_wake_control

    base_m, ctrl_m, _, gif_path = demo_wake_control.run_demo(
        backend="cpu",
        seed=3,
        out_dir=tmp_path,
        n_iters=1,
        pop_size=2,
        elite_k=1,
        grid=(80, 32, 8.0),
        env_steps=(30, 20, 10),
        eval_steps=(40, 20),
        gif_spec=(3, 5),
    )
    assert base_m["cd_mean"] > 0.0 and ctrl_m["cd_mean"] > 0.0
    assert gif_path.exists() and gif_path.stat().st_size > 0


def test_wing3d_opt_demo_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_wing3d_opt

    base_m, opt_m, _, gif_path = demo_wing3d_opt.run_demo(
        backend="cpu",
        seed=3,
        out_dir=tmp_path,
        n_iters=1,
        pop_size=2,
        elite_k=1,
        grid=(48, 24, 24, 10.0, 12.0),
        env_steps=(20, 15, 10),
        eval_steps=(30, 15),
        gif_spec=(2, 10),
    )
    assert base_m["cd"] > 0.0 and opt_m["cd"] > 0.0
    assert abs(base_m["cs"]) < 1e-3 and abs(opt_m["cs"]) < 1e-3
    assert gif_path.exists() and gif_path.stat().st_size > 0


def test_cylinder_afc_demo_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_cylinder_afc

    bench, unc_m, ctl_m, gif_path = demo_cylinder_afc.run_demo(
        backend="cpu",
        seed=3,
        out_dir=tmp_path,
        n_iters=1,
        pop_size=2,
        elite_k=1,
        grid=(80, 32, 8.0),
        sponge=(8, 0.4),
        warmup_steps=30,
        bench_steps=30,
        train_steps=3,
        eval_steps=4,
        n_substeps=10,
        ramp_chunks=2,
        capture_every=2,
        eval_phases=(0,),
        export_gif=True,
    )
    assert bench["cd_mean"] > 0.0 and unc_m["cd_mean"] > 0.0 and ctl_m["cd_mean"] > 0.0
    assert gif_path is not None and gif_path.exists() and gif_path.stat().st_size > 0


def test_train_and_benchmark_afc_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    _ensure_examples_on_path()
    import json

    import benchmark_afc
    import train_afc

    tiny_cfg = dict(
        backend="cpu",
        device="cpu",
        reynolds=60.0,
        smagorinsky_cs=0.0,
        total_timesteps=12,
        eval_interval=6,
        eval_phases=(0, 4),
        grid=(80, 32, 8.0),
        sponge=(8, 0.4),
        warmup_steps=20,
        n_substeps=10,
        ramp_chunks=2,
        max_steps=3,
        verbose=0,
    )
    # Verify all three SB3 algorithms (PPO, SAC, TD3) and JSON output via train_afc.
    for algo in ("ppo", "sac", "td3"):
        res = train_afc.run_train_afc(algo=algo, seed=0, out_dir=tmp_path / algo, **tiny_cfg)
        json_path = tmp_path / algo / f"{algo}_seed0.json"
        assert json_path.exists()
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["algo"] == algo
        assert len(loaded["learning_curve"]) >= 2
        assert np.isfinite(res["eval_4phase"]["mean_return"])

    # Verify multi-seed aggregation and PNG export via benchmark_afc.
    fig_path = tmp_path / "afc_bench.png"
    summary, saved_fig = benchmark_afc.run_benchmark(
        algos=("ppo", "sac"),
        seeds=(0, 1),
        out_dir=tmp_path / "bench",
        fig_path=fig_path,
        include_cem=False,
        **tiny_cfg,
    )
    assert set(summary["algorithms"].keys()) == {"ppo", "sac"}
    assert saved_fig.exists() and saved_fig.stat().st_size > 0


def test_sphere3d_afc_demo_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_sphere3d_afc

    bench, unc_m, ctl_m, gif_path = demo_sphere3d_afc.run_demo(
        backend="cpu",
        seed=3,
        out_dir=tmp_path,
        n_iters=1,
        pop_size=2,
        elite_k=1,
        grid=(48, 24, 24, 6.0),
        reynolds=40.0,
        smagorinsky_cs=0.14,
        sponge=(6, 0.4),
        warmup_steps=15,
        bench_steps=20,
        train_steps=2,
        eval_steps=3,
        n_substeps=10,
        ramp_chunks=2,
        capture_every=2,
        eval_phases=(0,),
        export_gif=True,
        use_pyvista=False,
    )
    assert bench["cd_mean"] > 0.0 and unc_m["cd_mean"] > 0.0 and ctl_m["cd_mean"] > 0.0
    assert gif_path is not None and gif_path.exists() and gif_path.stat().st_size > 0


def test_train_afc_batched_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _ensure_examples_on_path()
    import json

    import train_afc_batched

    fig_path = tmp_path / "batched_curve.png"
    res = train_afc_batched.run_train_afc_batched(
        num_envs=2,
        rollout_steps=3,
        reynolds=60.0,
        smagorinsky_cs=0.0,
        backend="cpu",
        total_timesteps=12,
        seed=0,
        eval_every_updates=1,
        eval_phases=(0, 4),
        out_dir=tmp_path / "run",
        export_fig=fig_path,
        grid=(80, 32, 8.0),
        sponge=(8, 0.4),
        warmup_steps=20,
        n_substeps=10,
        ramp_chunks=2,
        max_steps=3,
        verbose=0,
    )
    json_path = tmp_path / "run" / "batched_ppo_seed0.json"
    assert json_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["algo"] == "batched_ppo_gpu"
    assert len(loaded["learning_curve"]) >= 2
    assert np.isfinite(res["eval_4phase"]["mean_return"])
    assert fig_path.exists() and fig_path.stat().st_size > 0


def test_ahmed_body_demo_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_ahmed_body

    fig_path = tmp_path / "ahmed_smoke.png"
    results, saved = demo_ahmed_body.run_demo(
        backend="cpu",
        angles=(25.0, 35.0),
        hero_angles=(25.0, 35.0),
        grid=(56, 22, 24),
        target_length=22.0,
        stilt_diameter=0.10,
        reynolds_l=80.0,
        u_inlet=0.05,
        smagorinsky_cs=0.14,
        sponge=(6, 0.4),
        warmup_steps=15,
        avg_steps=10,
        sample_stride=5,
        out_dir=tmp_path / "ahmed",
        fig_path=fig_path,
        export_vtk=True,
        use_pyvista=False,
    )
    assert len(results) == 2
    for row in results:
        assert row["cd"] > 0.0
        assert row["cd_body"] > 0.0 and row["cd_stilts"] > 0.0
        assert abs(row["cd_body"] + row["cd_stilts"] - row["cd"]) < 1e-10
    assert saved.exists() and saved.stat().st_size > 0
    assert (tmp_path / "ahmed" / "vtk" / "ahmed_25deg_flow.vti").exists()
    assert (tmp_path / "ahmed" / "vtk" / "ahmed_25deg_surface.vtp").exists()


def test_wind_tunnel_stl_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import wind_tunnel_stl

    from aero_rl import TriangleMesh, save_stl_binary

    # Build a tiny car-like box oriented along y (length) and z (height) to exercise axis alignment.
    c = np.array(
        [
            [-0.4, -1.0, 0.0],
            [0.4, -1.0, 0.0],
            [0.4, 1.0, 0.0],
            [-0.4, 1.0, 0.0],
            [-0.4, -1.0, 0.5],
            [0.4, -1.0, 0.5],
            [0.4, 1.0, 0.5],
            [-0.4, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    faces = [
        (0, 2, 1),
        (0, 3, 2),
        (4, 5, 6),
        (4, 6, 7),
        (0, 1, 5),
        (0, 5, 4),
        (3, 7, 6),
        (3, 6, 2),
        (0, 4, 7),
        (0, 7, 3),
        (1, 2, 6),
        (1, 6, 5),
    ]
    tris = np.array([[c[a], c[b], c[d]] for a, b, d in faces], dtype=np.float64)
    stl_path = save_stl_binary(TriangleMesh.from_triangles(tris), tmp_path / "mini_car.stl")

    png_path = tmp_path / "mini_car.png"
    res = wind_tunnel_stl.run_stl_wind_tunnel(
        stl_path,
        model_name="Mini Car",
        backend="cpu",
        nose_axis="auto",
        up_axis="auto",
        grid=(44, 18, 20),
        target_length=16.0,
        ground_clearance=0.0,
        reynolds_l=60.0,
        u_inlet=0.05,
        smagorinsky_cs=0.14,
        sponge=(6, 0.4),
        warmup_steps=12,
        avg_steps=8,
        sample_stride=4,
        out_dir=tmp_path / "out",
        png_path=png_path,
        gif_path=None,
        export_vtk=True,
        curved=True,
        mask_check=True,
        use_pyvista=False,
    )
    assert res["nose_axis"] == "-y" and res["up_axis"] == "+z"
    assert res["curved"] is True and res["curved_links"] > 0
    assert res["cd"] > 0.0 and np.isfinite(res["cl"]) and np.isfinite(res["cm"])
    assert png_path.exists() and png_path.stat().st_size > 0
    assert (tmp_path / "out" / "mask_check.png").exists()
    assert (tmp_path / "out" / "vtk" / "mini_car_flow.vti").exists()
    assert (tmp_path / "out" / "vtk" / "mini_car_surface.vtp").exists()


def test_bouzidi_accuracy_demo_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_bouzidi_accuracy

    fig_path = tmp_path / "bouzidi_smoke.png"
    summary, saved = demo_bouzidi_accuracy.run_demo(
        backend="cpu",
        nys_2d=(9, 13),
        radii_3d=(4.3, 5.8),
        shift_grid=(28, 14, 14),
        shift_radius=2.6,
        shift_steps=20,
        n_shifts=3,
        bench_grid=(24, 12, 12),
        bench_radius=2.6,
        bench_warmup=5,
        bench_steps=10,
        out_dir=tmp_path / "bouzidi",
        fig_path=fig_path,
    )
    assert summary["poiseuille_2d"]["err_bouz"][-1] < summary["poiseuille_2d"]["err_stair"][-1]
    assert summary["pipe_3d"]["err_bouz"][-1] < summary["pipe_3d"]["err_stair"][-1]
    assert summary["throughput_3d"]["mlups_on"] > 0.0
    assert saved.exists() and saved.stat().st_size > 0


def test_demo_stl_ffd_opt_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import demo_stl_ffd_opt

    png_path = tmp_path / "ffd_smoke.png"
    gif_path = tmp_path / "ffd_smoke.gif"
    res = demo_stl_ffd_opt.run_demo(
        backend="cpu",
        seed=7,
        grid=(44, 18, 20),
        target_length=16.0,
        stilt_diameter=0.10,
        reynolds_l=60.0,
        u_inlet=0.05,
        smagorinsky_cs=0.14,
        sponge=(6, 0.4),
        n_sweep=3,
        n_iters=1,
        pop_size=2,
        elite_k=1,
        warmup_steps=10,
        n_substeps=6,
        force_avg_window=4,
        force_sample_stride=2,
        cold_warmup=10,
        cold_avg=6,
        cold_stride=2,
        n_morph_keyframes=2,
        out_dir=tmp_path / "ffd",
        png_path=png_path,
        gif_path=gif_path,
        export_vtk=True,
        use_pyvista=False,
    )
    assert res["cold_start"]["baseline"]["cd"] > 0.0
    assert res["cold_start"]["cem"]["cd"] > 0.0
    assert png_path.exists() and png_path.stat().st_size > 0
    assert gif_path.exists() and gif_path.stat().st_size > 0
    assert (tmp_path / "ffd" / "vtk" / "baseline_flow.vti").exists()
    assert (tmp_path / "ffd" / "vtk" / "optimized_surface.vtp").exists()


def test_train_afc_recurrent_and_benchmark_pomdp_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _ensure_examples_on_path()
    import benchmark_pomdp_afc
    import train_afc_recurrent

    # Direct GRU & MLP surface-layout smoke with sensor noise on tiny CPU grid.
    for policy in ("gru", "mlp"):
        res = train_afc_recurrent.run_train_afc_recurrent(
            policy=policy,  # type: ignore[arg-type]
            probe_layout="surface",
            history_len=1,
            obs_noise_std=0.05,
            hidden_size=16,
            num_envs=2,
            rollout_steps=4,
            reynolds=80.0,
            smagorinsky_cs=0.0,
            backend="cpu",
            total_timesteps=8,
            seed=0,
            update_epochs=2,
            num_minibatches=2,
            eval_every_updates=1,
            eval_phases=(0,),
            grid=(80, 32, 8.0),
            sponge=(6, 0.4),
            warmup_steps=16,
            n_substeps=10,
            ramp_chunks=2,
            max_steps=4,
            out_dir=tmp_path / f"rec_{policy}",
            verbose=0,
        )
        assert res["probe_layout"] == "surface"
        assert res["probe_fields"] == ["pressure"]
        assert res["n_probes"] == 12
        assert Path(res["checkpoint_path"]).exists()
        assert np.isfinite(res["final_eval"]["mean_return"])

    # Full benchmark_pomdp_afc end-to-end smoke exporting PNG + GIF on tiny CPU grid.
    fig_path = tmp_path / "pomdp_bench.png"
    gif_path = tmp_path / "surface_pomdp.gif"
    summary = benchmark_pomdp_afc.run_benchmark_pomdp(
        backend="cpu",
        seeds=(0,),
        num_envs=2,
        rollout_steps=4,
        total_timesteps_re100=8,
        total_timesteps_re800=8,
        re100_noise_std=0.10,
        re800_noise_std=0.20,
        eval_every_updates=1,
        eval_phases_re100=(0,),
        eval_phases_re800=(0,),
        grid=(80, 32, 8.0),
        sponge=(6, 0.4),
        warmup_steps=16,
        n_substeps=10,
        ramp_chunks=2,
        max_steps=4,
        gif_steps=4,
        out_dir=tmp_path / "pomdp_out",
        fig_path=fig_path,
        gif_path=gif_path,
        verbose=0,
    )
    assert fig_path.exists() and fig_path.stat().st_size > 0
    assert gif_path.exists() and gif_path.stat().st_size > 0
    assert (tmp_path / "pomdp_out" / "pomdp_benchmark_summary.json").exists()
    assert len(summary["re100_clean"]["surface_gru"]) == 1
    assert len(summary["re800_noisy"]["surface_gru"]) == 1


def test_train_airfoil_stall_afc_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _ensure_examples_on_path()
    import train_airfoil_stall_afc

    png_path = tmp_path / "stall_summary.png"
    gif_path = tmp_path / "stall_afc.gif"
    summary = train_airfoil_stall_afc.run_full_benchmark(
        backend="cpu",
        seeds=(0,),
        num_envs=2,
        rollout_steps=4,
        total_timesteps=8,
        eval_every_updates=1,
        eval_phases=(0,),
        grid=(120, 64, 28.0),
        sponge=(10, 0.4),
        warmup_steps=20,
        n_substeps=10,
        ramp_chunks=2,
        max_steps=4,
        max_phase_steps=0,
        f_plus_grid=(0.65,),
        out_dir=tmp_path / "stall_out",
        png_path=png_path,
        gif_path=gif_path,
        verbose=0,
    )
    assert summary["use_curved_boundary"] is True
    assert len(summary["wake_mlp"]) == 1 and len(summary["surface_gru"]) == 1
    assert summary["surface_gru"][0]["probe_layout"] == "surface"
    assert summary["surface_gru"][0]["probe_fields"] == ["pressure"]
    assert png_path.exists() and png_path.stat().st_size > 0
    assert gif_path.exists() and gif_path.stat().st_size > 0
    assert (tmp_path / "stall_out" / "stall_benchmark_summary.json").exists()


def test_benchmark_rl_v08a_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _ensure_examples_on_path()
    import benchmark_rl_v08a

    fig_path = tmp_path / "rl_v08a_smoke.png"
    summary = benchmark_rl_v08a.run_benchmark_v08a(
        backend="cpu",
        seeds=(0,),
        num_envs=2,
        cyl_grid=(80, 32, 8.0),
        cyl_sponge=(6, 0.4),
        cyl_warmup=16,
        cyl_substeps=8,
        cyl_ramp=2,
        cyl_max_steps=4,
        cyl_rollout=4,
        re100_ppo_steps=8,
        re100_sac_steps=8,
        re800_ppo_steps=8,
        re800_sac_steps=8,
        re800_noise=0.10,
        air_grid=(120, 64, 28.0),
        air_sponge=(10, 0.4),
        air_warmup=16,
        air_substeps=8,
        air_ramp=2,
        air_max_steps=4,
        air_max_phase=0,
        air_rollout=4,
        air_ppo_steps=8,
        air_sac_steps=8,
        re100_val_phases=(0,),
        re100_test_phases=(2,),
        re800_val_phases=(0,),
        re800_test_phases=(2,),
        air_val_phases=(0,),
        air_test_phases=(2,),
        cem_iters=1,
        cem_pop=2,
        sysid_steps=16,
        out_dir=tmp_path / "v08a_out",
        fig_path=fig_path,
        verbose=0,
    )
    assert fig_path.exists() and fig_path.stat().st_size > 0
    assert (tmp_path / "v08a_out" / "rl_v08a_summary.json").exists()
    assert np.isfinite(summary["bench_a_re100"]["equiv_sac"]["mean_return_mean"])
    assert np.isfinite(summary["bench_b_re800"]["clean"]["asym_gru_aux"]["mean_return_mean"])
    assert np.isfinite(summary["bench_b_re800"]["physics_recon"]["r2_cd"])
    assert np.isfinite(summary["bench_c_stall"]["asym_gru_aux"]["mean_return_mean"])


def test_benchmark_dr_v08b_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _ensure_examples_on_path()
    import benchmark_dr_v08b

    fig_path = tmp_path / "dr_v08b_smoke.png"
    summary = benchmark_dr_v08b.run_benchmark_dr_v08b(
        backend="cpu",
        seeds=(0,),
        num_envs=2,
        grid=(64, 32, 8.0),
        sponge=(6, 0.4),
        test_reynolds=(80.0, 200.0, 500.0),
        warmup_steps=16,
        baseline_window=8,
        n_substeps=8,
        ramp_chunks=2,
        max_steps=4,
        rollout_steps=4,
        max_phase_steps=4,
        reset_phase_steps=2,
        total_timesteps=8,
        sac_timesteps=8,
        val_phases=(0,),
        test_phases=(2,),
        out_dir=tmp_path / "dr_out",
        fig_path=fig_path,
        smoke=True,
        verbose=0,
    )
    assert fig_path.exists() and fig_path.stat().st_size > 0
    assert (tmp_path / "dr_out" / "dr_v08b_summary.json").exists()
    assert np.isfinite(summary["re_sweep"]["methods"]["dr_gru_ppo"]["200"]["mean_return_mean"])
    assert np.isfinite(summary["gust_eval"]["methods"]["dr_sac"]["mean_return_mean"])
    assert summary["refill_bench"]["airfoil_2d"]["step0_zero_init_max_drho"] > 0.0
    assert summary["refill_bench"]["wing_3d"]["step0_zero_init_max_drho"] > 0.0
    assert np.isfinite(summary["refill_bench"]["airfoil_2d"]["spike_reduction_pct"])
    assert np.isfinite(summary["refill_bench"]["wing_3d"]["rms_reduction_pct"])


def test_benchmark_numerics_v09a_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import benchmark_numerics_v09a

    fig_path = tmp_path / "cfd_numerics_v09a_smoke.png"
    summary, saved = benchmark_numerics_v09a.run_benchmark(
        backend="cpu",
        bluff_grid=(48, 20, 22),
        bluff_length=18.0,
        bluff_stilt_diameter=0.10,
        bluff_reynolds=80.0,
        bluff_steps=40,
        bluff_stride=10,
        pois_nx=64,
        pois_ny=10,
        pois_steps=120,
        perf_grid_2d=(32, 16),
        perf_grid_3d=(16, 10, 10),
        perf_grid_batched=(32, 16, 2),
        perf_warmup=4,
        perf_timed=8,
        stab_steps_2d=20,
        stab_steps_3d=12,
        out_dir=tmp_path / "v09a_out",
        fig_path=fig_path,
    )
    assert saved.exists() and saved.stat().st_size > 0
    assert (tmp_path / "v09a_out" / "summary.json").exists()
    assert summary["acoustic_2d"]["nscbc_energy_ratio"] > 15.0
    assert summary["acoustic_3d"]["nscbc_energy_ratio"] > 15.0
    assert summary["perf"]["mlups_3d"]["HRR + Vreman + NSCBC"] > 0.0


def test_benchmark_shape_opt_v09b_smoke(tmp_path: Path) -> None:
    _ensure_examples_on_path()
    import benchmark_shape_opt_v09b

    fig_path = tmp_path / "shape_opt_v09b_smoke.png"
    summary, saved = benchmark_shape_opt_v09b.run_benchmark(
        backend="cpu",
        seed=7,
        grid_2d=(72, 32),
        chord_2d=16.0,
        reynolds_2d=80.0,
        budget_2d=6,
        pop_2d=6,
        eval_steps_2d=(12, 8, 4),
        cold_steps_2d=(12, 6),
        grid_3d=(48, 20, 22),
        length_3d=18.0,
        stilt_diam_3d=0.10,
        reynolds_3d=80.0,
        budget_3d=6,
        pop_3d=6,
        nscbc_steps_3d=(10, 6, 4, 2),
        zouhe_steps_3d=(12, 8, 4, 2),
        cold_steps_3d=(10, 4, 2),
        out_dir=tmp_path / "v09b_out",
        fig_path=fig_path,
    )
    assert saved.exists() and saved.stat().st_size > 0
    assert (tmp_path / "v09b_out" / "summary.json").exists()
    assert summary["bench_2d"]["cold"]["baseline"]["cd"] > 0.0
    assert summary["bench_3d"]["cold"]["baseline"]["cd"] > 0.0


def test_train_sphere3d_afc_smoke(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    _ensure_examples_on_path()
    import train_sphere3d_afc

    tiny_kw = dict(
        backend="cpu",
        seed=0,
        equivariant=True,
        total_timesteps=8,
        hidden_size=16,
        utd_ratio=1.0,
        batch_size=4,
        learning_starts=4,
        rollout_steps=4,
        eval_every_steps=4,
        grid=(48, 24, 24, 6.0),
        reynolds=40.0,
        smagorinsky_cs=0.14,
        sponge=(6, 0.4),
        history_len=2,
        warmup_steps=15,
        n_substeps=8,
        ramp_chunks=2,
        max_steps=4,
        max_phase_steps=4,
        eval_phases=(0, 4),
        verbose=0,
    )
    for algo in ("sac", "ppo"):
        res = train_sphere3d_afc.run_train_sphere3d_afc(
            algo=algo,  # type: ignore[arg-type]
            out_dir=tmp_path / algo,
            **tiny_kw,
        )
        assert res["act_dim"] == 2
        assert np.isfinite(res["controlled"]["mean_return"])
        assert (tmp_path / algo / f"sphere3d_{algo}_seed0.json").exists()
