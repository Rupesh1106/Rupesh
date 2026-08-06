import sys
import subprocess


def main():
    """Main CLI entry point."""
    if len(sys.argv) > 1:
        command = sys.argv[1]
        if command == "train":
            from train import main as train_main
            train_main()
        elif command == "evaluate":
            from evaluate import main as eval_main
            eval_main()
        elif command == "infer":
            from inference import main as infer_main
            infer_main()
        elif command == "webcam":
            from webcam import main as webcam_main
            webcam_main()
        elif command == "ui":
            subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
                          "--theme.base", "dark"])
        else:
            print_usage()
    else:
        # Default: launch Streamlit
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py",
                      "--theme.base", "dark"])


def print_usage():
    """Print command line usage."""
    print("""Usage: python app.py [command]
    
Commands:
    train     - Train the model
    evaluate  - Evaluate the model
    infer     - Run inference on a video
    webcam    - Run webcam recognition
    ui        - Launch Streamlit web interface (default)
    """)


if __name__ == "__main__":
    main()
