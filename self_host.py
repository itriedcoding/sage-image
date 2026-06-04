"""Self-host Sage-T2I with Gradio share link.
Run:  python self_host.py
This creates a public URL anyone can use to generate images.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    os.environ["GRADIO_SHARE"] = "1"
    import app as gradio_app
    # The app.py already has share=True fallback
