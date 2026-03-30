"""
Main entry point for the RUL Prediction project.

Usage:
    python main.py train        Train a new model (GPU recommended)
    python main.py predict      Run inference with pre-trained model
    python main.py dashboard    Launch interactive web dashboard
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description="RUL Prediction — NASA C-MAPSS Turbofan Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py train       Train a new LSTM model (use Kaggle GPU)
  python main.py predict     Predict RUL with existing model
  python main.py dashboard   Launch interactive web dashboard
        """
    )
    parser.add_argument(
        "mode",
        choices=["train", "predict", "evaluate", "dashboard"],
        help="Pipeline mode: train, predict, evaluate, or dashboard"
    )
    parser.add_argument(
        "--port", type=int, default=8050,
        help="Port for dashboard server (default: 8050)"
    )

    args = parser.parse_args()

    if args.mode == "train":
        from src.train import train
        train()

    elif args.mode in ("predict", "evaluate"):
        from src.predict import predict
        predict()

    elif args.mode == "dashboard":
        import os
        import webbrowser
        from http.server import HTTPServer, SimpleHTTPRequestHandler

        # Generate fresh data
        print("\n  Generating dashboard data...\n")
        from src.generate_dashboard_data import generate_dashboard_data
        generate_dashboard_data()

        # Serve dashboard
        dashboard_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "dashboard"
        )
        os.chdir(dashboard_dir)

        port = args.port
        server = HTTPServer(("localhost", port), SimpleHTTPRequestHandler)
        url = f"http://localhost:{port}"

        print(f"\n  {'=' * 50}")
        print(f"   Dashboard running at: {url}")
        print(f"   Press Ctrl+C to stop")
        print(f"  {'=' * 50}\n")

        webbrowser.open(url)

        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n  Dashboard stopped.")
            server.server_close()


if __name__ == "__main__":
    main()
