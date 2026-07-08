"""Import smoke test for the RL benchmark stack."""

import sys


def module_version(module) -> str:
    if hasattr(module, "__version__"):
        return str(module.__version__)
    if hasattr(module, "get_version"):
        return str(module.get_version())
    return "unknown"


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.version})")

    modules = [
        "jsbsim",
        "gymnasium",
        "stable_baselines3",
        "numpy",
        "torch",
    ]

    for name in modules:
        try:
            module = __import__(name)
            version = module_version(module)
            print(f"{name}: OK ({version})")
        except Exception as exc:
            print(f"{name}: FAIL ({exc})")
            return 1

    print("All imports passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
