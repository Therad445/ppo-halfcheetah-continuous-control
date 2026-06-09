from pathlib import Path
import py_compile

root = Path(__file__).resolve().parents[1]

required = [
    "README.md",
    "PROJECT_SUMMARY.md",
    "requirements.txt",
    "notebooks/ppo_halfcheetah_continuous_control.ipynb",
    "reports/ppo_halfcheetah_report.html",
    "src/gae.py",
    "configs/smooth_conservative_seed11.yaml",
    "assets/plots/01_raw_episode_reward.png",
    "artifacts/results/final_summary.json",
    "artifacts/results/seed_results.csv",
]

missing = [path for path in required if not (root / path).exists()]

if missing:
    print("Missing required files:")
    for path in missing:
        print(f"  - {path}")
    raise SystemExit(1)

py_compile.compile(str(root / "src/gae.py"), doraise=True)

print("Project check passed.")
