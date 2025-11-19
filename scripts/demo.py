import argparse
from pathlib import Path

from longvidqa import LongVidQAPipeline

def main():
    parser = argparse.ArgumentParser(description="LongVidQA demo script.")
    parser.add_argument(
        "--youtube-url",
        type=str,
        required=True,
        help="YouTube URL to process.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="When did the presenter define cross-entropy?",
        help="Question to ask about the video.",
    )
    parser.add_argument(
        "--workdir",
        type=str,
        default="./workspace_longvidqa_demo",
        help="Workspace directory for intermediate files.",
    )
    args = parser.parse_args()

    pipeline = LongVidQAPipeline(workdir=Path(args.workdir))
    pipeline.from_youtube(args.youtube_url)
    pipeline.transcribe()
    pipeline.segment()
    pipeline.build_index()

    ans, evidence = pipeline.ask(args.question, k=6, verbose=True)

    try:
        highlight_path = pipeline.build_highlight_from_evidence(
            evidence, out_name="highlight.mp4", pad_each=0.5, max_total=75.0
        )
        print("Highlight saved to:", highlight_path)
    except Exception as e:
        print("Highlight creation failed:", e)

if __name__ == "__main__":
    main()