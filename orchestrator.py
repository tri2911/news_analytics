"""Run the news-summary pipeline. Steps can be run individually, skipped, or
chained — useful for debugging without re-doing expensive work.

Steps (in order):
  ingest      pull RSS, embed, topic-filter, store in Qdrant
  cluster     UMAP + HDBSCAN + c-TF-IDF; write themes.json
  visualize   generate cluster scatter + theme-size plots (PNG)
  summarize   for each top theme, LLM title + 2-3 sentence summary
              (writes themes_summary.{json,md})
  outline     plan the report for the chosen theme (writes outline.json).
              If --theme is not given, prompts interactively.
  write       ReAct agent writes each section + regenerates intro
              (writes report.json)
  charts      consultant LLM decides charts per section; matplotlib renders
              them as PNG (writes chart_specs.json + charts.json + PNGs)
  render      assemble the final A4 news report (writes report.md +
              report.html + report.pdf)

Examples (default plan stops at `summarize` so you can pick a theme):
  python orchestrator.py                          # ingest → ... → summarize
  python orchestrator.py --from outline           # pick theme + plan + write
                                                  # + charts + render
  python orchestrator.py --theme 2 --from outline # skip the picker, use #2
  python orchestrator.py --step render            # re-render after edits
  python orchestrator.py --skip charts            # write report without charts
  python orchestrator.py --enrich                 # full-text article bodies
"""
from __future__ import annotations
import argparse
import sys
import time
from typing import Callable, Dict, List


STEPS = ["ingest", "cluster", "visualize", "summarize",
         "outline", "write", "charts", "render"]
# Default plan when no --step/--only/--from is given: stop after summarize so
# the user can review the themes and pick which one to write about.
DEFAULT_PLAN = ["ingest", "cluster", "visualize", "summarize"]


def _step_ingest(args):
    from pipeline.rss_ingest import ingest_from_rss
    ingest_from_rss(
        enrich_full_text=args.enrich,
        threshold=args.threshold,
        fresh=not args.append,
        max_age_days=args.max_age_days,
    )


def _step_cluster(args):
    from pipeline.clustering import run_clustering
    run_clustering(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        cluster_selection_method=args.cluster_selection,
        top_n_themes=args.top_n_themes,
    )


def _step_visualize(args):
    from pipeline.visualize import make_all
    make_all()


def _step_summarize(args):
    from pipeline.topic_summarizer import summarize_themes
    summarize_themes(
        top_n=args.top_n_themes,
        articles_per_theme=args.articles_per_theme,
    )


def _step_outline(args):
    from pipeline.outline_generator import generate_outline
    generate_outline(theme_rank=args.theme)


def _step_write(args):
    from pipeline.section_writer import write_report
    write_report()


def _step_charts(args):
    from pipeline.chart_consultant import consult_all
    from pipeline.chart_renderer import render_all
    print("[1/2] consulting chart specs per section...")
    consult_all()
    print("\n[2/2] rendering charts...")
    render_all()


def _step_render(args):
    from pipeline.news_report import build_news_report
    build_news_report()


RUNNERS: Dict[str, Callable] = {
    "ingest": _step_ingest,
    "cluster": _step_cluster,
    "visualize": _step_visualize,
    "summarize": _step_summarize,
    "outline": _step_outline,
    "write": _step_write,
    "charts": _step_charts,
    "render": _step_render,
}


def _resolve_plan(args) -> List[str]:
    if args.step:
        plan = [args.step]
    elif args.only:
        plan = [s.strip() for s in args.only.split(",") if s.strip()]
    elif args.from_step:
        plan = STEPS[STEPS.index(args.from_step):]
    else:
        plan = list(DEFAULT_PLAN)
    if args.skip:
        skips = {s.strip() for s in args.skip.split(",")}
        plan = [s for s in plan if s not in skips]
    unknown = [s for s in plan if s not in RUNNERS]
    if unknown:
        raise SystemExit(f"unknown step(s): {unknown}. valid: {STEPS}")
    return plan


def _fmt_dur(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    m, s = divmod(seconds, 60)
    return f"{int(m)}m{s:.0f}s"


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--step", choices=STEPS, help="run a single step")
    grp.add_argument("--only", help="comma-separated steps to run")
    grp.add_argument("--from", dest="from_step", choices=STEPS,
                     help="run from this step to the end")
    p.add_argument("--skip", help="comma-separated steps to skip")

    p.add_argument("--enrich", action="store_true",
                   help="fetch full article text during ingest (slower, richer)")
    p.add_argument("--append", action="store_true",
                   help="don't reset Qdrant before ingest (accumulate across runs)")
    p.add_argument("--threshold", type=float, default=0.32,
                   help="topic-filter cosine threshold (default 0.32)")
    p.add_argument("--max-age-days", dest="max_age_days", type=int, default=3,
                   help="drop RSS items older than N days (default 3)")
    p.add_argument("--min-cluster-size", dest="min_cluster_size",
                   type=int, default=4,
                   help="HDBSCAN min cluster size (default 4; smaller = more themes)")
    p.add_argument("--min-samples", dest="min_samples", type=int, default=2,
                   help="HDBSCAN min_samples (default 2; smaller = less noise, more clusters)")
    p.add_argument("--cluster-selection", dest="cluster_selection",
                   choices=["leaf", "eom"], default="leaf",
                   help="HDBSCAN cluster selection method "
                        "(leaf = more granular, eom = fewer/larger; default leaf)")
    p.add_argument("--top-n-themes", dest="top_n_themes",
                   type=int, default=6,
                   help="how many themes to surface and summarize (default 6)")
    p.add_argument("--articles-per-theme", dest="articles_per_theme",
                   type=int, default=5,
                   help="sample article count shown per theme in summarize step")
    p.add_argument("--theme", type=int, default=None,
                   help="which theme rank (1-based) to write about. "
                        "If omitted, the outline step prompts interactively.")

    args = p.parse_args()
    plan = _resolve_plan(args)
    print(f"=== plan: {' -> '.join(plan)} ===")

    overall = time.time()
    for s in plan:
        print(f"\n--- step: {s} ---")
        t0 = time.time()
        try:
            RUNNERS[s](args)
        except KeyboardInterrupt:
            print(f"!! interrupted during '{s}'")
            sys.exit(130)
        except Exception as e:
            print(f"!! step '{s}' failed: {type(e).__name__}: {e}")
            sys.exit(1)
        print(f"--- {s} done in {_fmt_dur(time.time() - t0)} ---")
    print(f"\n=== pipeline complete in {_fmt_dur(time.time() - overall)} ===")


if __name__ == "__main__":
    main()
