import subprocess
import sys
import os
from pathlib import Path

os.chdir(Path(__file__).parent)

def run_train(no_cache=False):
    print("=" * 50)
    print("TRAINING MODEL")
    print("=" * 50)
    cmd = [
        sys.executable, "train_model.py",
        "--metadata", "data/raw/metadata.csv",
        "--data-dir", "data/raw",
        "--model-path", "data/models/fusion_model.pkl"
    ]
    if no_cache:
        cmd.append("--no-cache")
    subprocess.run(cmd)

def run_app():
    print("=" * 50)
    print("STARTING WEB APP")
    print("=" * 50)
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "app/streamlit_app.py"
    ])

def run_test():
    print("=" * 50)
    print("RUNNING TESTS")
    print("=" * 50)
    subprocess.run([sys.executable, "tests/test_modules.py"])

def run_analyze():
    print("=" * 50)
    print("ANALYZE RESULTS")
    print("=" * 50)
    subprocess.run([sys.executable, "analyze_results.py"])

def main():
    print("\nBelay - Lie Detection System")
    print("-" * 30)
    print("1. Train model (with cache)")
    print("2. Train model (no cache)")
    print("3. Run web app")
    print("4. Analyze results")
    print("5. Run tests")
    print("6. Train + Run app")
    print("0. Exit")
    print("-" * 30)
    
    choice = input("Select option: ").strip()
    
    if choice == "1":
        run_train(no_cache=False)
    elif choice == "2":
        run_train(no_cache=True)
    elif choice == "3":
        run_app()
    elif choice == "4":
        run_analyze()
    elif choice == "5":
        run_test()
    elif choice == "6":
        run_train()
        run_app()
    elif choice == "0":
        print("Bye!")
    else:
        print("Invalid option")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "train":
            run_train()
        elif cmd == "train-fresh":
            run_train(no_cache=True)
        elif cmd == "app":
            run_app()
        elif cmd == "analyze":
            run_analyze()
        elif cmd == "test":
            run_test()
        else:
            print(f"Unknown command: {cmd}")
            print("Usage: python run.py [train|train-fresh|app|analyze|test]")
    else:
        main()
